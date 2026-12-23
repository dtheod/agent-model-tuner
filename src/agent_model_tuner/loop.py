"""The propose -> evaluate -> keep-if-better loop, with a run folder that allows resume.

Run folder layout (`<runs_dir>/<run_id>/`):
	config.yaml        the configuration used
	log.jsonl          one record per step (step 0 is the baseline)
	best/<editable>    best version so far
	steps/NNN/         the code tried, prompt, reply and command output for step NNN
	final.json         baseline vs best on validation and holdout
	report.md          human-readable summary
"""

import dataclasses
import json
import time
from datetime import datetime
from pathlib import Path

import yaml

from . import agent
from .config import Config
from .runner import Evaluation, evaluate, is_better, score_with


def start_run(config: Config) -> Path:
	run_dir = Path(config.runs_dir) / datetime.now().strftime("%Y%m%d-%H%M%S")
	run_dir.mkdir(parents=True)
	(run_dir / "config.yaml").write_text(
		yaml.safe_dump(dataclasses.asdict(config), sort_keys=False)
	)
	return run_dir


def run_loop(config: Config, run_dir: Path, echo=print) -> dict:
	"""Run (or resume) the loop in `run_dir` until `config.iterations` proposals are tried.

	Always leaves the best version found in the editable file, even when interrupted.
	"""
	editable = config.editable_path
	name = Path(config.editable).name
	records = _read_log(run_dir)

	if records:  # resume
		best_code = (run_dir / "best" / name).read_text()
		editable.write_text(best_code)
		echo(f"resuming {run_dir.name} after step {records[-1]['step']}")
	else:
		best_code = editable.read_text()
		records.append(_baseline(config, run_dir, best_code, echo))
	best = records[-1]["best"]

	try:
		for step in range(records[-1]["step"] + 1, config.iterations + 1):
			step_dir = run_dir / "steps" / f"{step:03d}"
			step_dir.mkdir(parents=True, exist_ok=True)
			started = time.time()

			prompt = agent.build_prompt(best_code, best, records[1:], config)
			reply = agent.ask(prompt, config)
			(step_dir / "prompt.txt").write_text(prompt)
			(step_dir / "reply.txt").write_text(reply)
			proposal = agent.parse_reply(reply)

			if proposal is None:
				record = {
					"status": "no_proposal",
					"score": None,
					"summary": "",
					"error": "reply had no fenced code block",
				}
			else:
				(step_dir / name).write_text(proposal.code)
				editable.write_text(proposal.code)
				result = evaluate(config)
				_save_logs(step_dir, result)
				kept = is_better(result.score, best, config.goal, config.min_delta)
				status = (
					"kept"
					if kept
					else ("discarded" if result.status == "ok" else result.status)
				)
				record = {
					"status": status,
					"score": result.score,
					"summary": proposal.summary,
					"error": result.error,
				}
				if kept:
					best, best_code = result.score, proposal.code
					_write(run_dir / "best" / name, best_code)
				else:
					editable.write_text(best_code)

			record = {
				"step": step,
				**record,
				"best": best,
				"duration_s": round(time.time() - started, 1),
			}
			_append_log(run_dir, record)
			records.append(record)
			echo(
				f"step {step}: {config.metric} {_fmt(record['score'])} [{record['status']}] (best {_fmt(best)}) {record['summary']}"
			)
	finally:
		editable.write_text(best_code)

	return _finish(config, run_dir, records, echo)


def _baseline(config: Config, run_dir: Path, code: str, echo) -> dict:
	step_dir = run_dir / "steps" / "000"
	_write(step_dir / Path(config.editable).name, code)
	_write(run_dir / "best" / Path(config.editable).name, code)
	result = evaluate(config)
	_save_logs(step_dir, result)
	holdout = _holdout(config, step_dir) if result.status == "ok" else None
	record = {
		"step": 0,
		"status": "baseline",
		"score": result.score,
		"summary": "original file",
		"error": result.error,
		"best": result.score,
		"holdout": holdout,
	}
	_append_log(run_dir, record)
	echo(
		f"baseline {config.metric} {_fmt(result.score)}"
		+ (f"  (error: {result.error.splitlines()[0]})" if result.error else "")
	)
	return record


def _holdout(config: Config, step_dir: Path) -> float | None:
	if not config.holdout:
		return None
	value, result = score_with(config.holdout, config)
	_write(step_dir / "holdout.stdout", result.stdout)
	_write(step_dir / "holdout.stderr", result.stderr)
	return value


def _finish(config: Config, run_dir: Path, records: list[dict], echo) -> dict:
	"""Re-run the best version, score it on validation and holdout, write the report."""
	baseline = records[0]
	kept = [r for r in records if r["status"] == "kept"]
	best_step = kept[-1]["step"] if kept else 0

	final_dir = run_dir / "final"
	final_dir.mkdir(exist_ok=True)
	rerun = evaluate(config)  # the editable file holds the best version here
	_save_logs(final_dir, rerun)
	holdout = _holdout(config, final_dir) if rerun.status == "ok" else None

	final = {
		"metric": config.metric,
		"goal": config.goal,
		"steps_tried": len(records) - 1,
		"kept_steps": [r["step"] for r in kept],
		"baseline": {"val": baseline["score"], "holdout": baseline.get("holdout")},
		"best": {
			"step": best_step,
			"val": records[-1]["best"],
			"val_rerun": rerun.score,
			"holdout": holdout,
		},
	}
	(run_dir / "final.json").write_text(json.dumps(final, indent=2))
	(run_dir / "report.md").write_text(_report(config, records, final))

	echo(
		f"FINAL best {config.metric} {_fmt(final['best']['val'])} (step {best_step}, re-run {_fmt(rerun.score)})"
	)
	if config.holdout:
		echo(
			f"holdout {config.metric}: baseline {_fmt(final['baseline']['holdout'])} -> best {_fmt(holdout)}"
		)
	echo(f"run folder: {run_dir}")
	return final


def _report(config: Config, records: list[dict], final: dict) -> str:
	b, f = final["baseline"], final["best"]
	lines = [
		f"# Tuning report: `{config.editable}`",
		"",
		f"Metric `{config.metric}` ({'lower' if config.goal == 'min' else 'higher'} is better), "
		f"`min_delta` {config.min_delta:g}, agent `{config.agent.backend}` / `{config.agent.model}`.",
		"",
		"| | validation | holdout |",
		"|---|---|---|",
		f"| baseline | {_fmt(b['val'])} | {_fmt(b['holdout'])} |",
		f"| best (step {f['step']}) | {_fmt(f['val'])} (re-run {_fmt(f['val_rerun'])}) | {_fmt(f['holdout'])} |",
		"",
		"The holdout is scored only for the baseline and the final best, and is never shown to the agent. "
		"A validation gain that does not show up on the holdout suggests overfitting to the validation split.",
		"",
		"## Steps",
		"",
		"| step | status | score | best | change |",
		"|---|---|---|---|---|",
	]
	for r in records:
		change = (r.get("summary") or "").replace("|", "\\|")
		lines.append(
			f"| {r['step']} | {r['status']} | {_fmt(r['score'])} | {_fmt(r['best'])} | {change} |"
		)
	return "\n".join(lines) + "\n"


def _save_logs(step_dir: Path, result: Evaluation) -> None:
	for name, output in result.logs.items():
		_write(step_dir / f"{name}.stdout", output.stdout)
		_write(step_dir / f"{name}.stderr", output.stderr)


def _read_log(run_dir: Path) -> list[dict]:
	log = run_dir / "log.jsonl"
	return (
		[json.loads(line) for line in log.read_text().splitlines() if line.strip()]
		if log.exists()
		else []
	)


def _append_log(run_dir: Path, record: dict) -> None:
	with open(run_dir / "log.jsonl", "a") as f:
		f.write(json.dumps(record) + "\n")


def _write(path: Path, text: str) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_text(text)


def _fmt(value: float | None) -> str:
	return f"{value:.6g}" if value is not None else "n/a"
