"""Classical black-box HPO baseline: Optuna TPE or random search over a declared space.

Uses the same `run` / `score` / `holdout` commands as the agent loop, so the score
always comes from the fixed scorer. Trial parameters are written to `params.json`
(or `TUNER_PARAMS`); the editable file is left unchanged.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import yaml

from .config import Config
from .loop import _append_log, _fmt, _holdout, _save_logs, _write, start_run
from .runner import evaluate, is_better

SAMPLERS = ("tpe", "random")
PARAM_TYPES = ("int", "float", "categorical")


def require_optuna():
	"""Import Optuna, or exit with an install hint. Optuna is an optional extra."""
	try:
		import optuna
	except ImportError as e:
		raise SystemExit(
			"baseline mode needs Optuna. Install the optional extra, e.g.\n"
			"  uv sync --extra baseline\n"
			'  pip install "agent-model-tuner[baseline]"'
		) from e
	return optuna


def load_search_space(config: Config, space_path: str | Path | None = None) -> dict:
	"""Load and validate the search space from `--space` or `config.search_space`."""
	if space_path is not None:
		raw = yaml.safe_load(Path(space_path).read_text())
		if isinstance(raw, dict) and "search_space" in raw and len(raw) == 1:
			raw = raw["search_space"]
	else:
		raw = config.search_space
	if not raw or not isinstance(raw, dict):
		raise ValueError(
			"baseline mode needs a search space: set `search_space` in the config "
			"or pass --space FILE"
		)
	return {name: _validate_param(name, spec) for name, spec in raw.items()}


def _validate_param(name: str, spec: object) -> dict:
	if not isinstance(spec, dict) or "type" not in spec:
		raise ValueError(f"search_space.{name} must be a mapping with a `type`")
	kind = spec["type"]
	if kind not in PARAM_TYPES:
		raise ValueError(
			f"search_space.{name}.type must be one of {PARAM_TYPES}, got {kind!r}"
		)
	if kind == "categorical":
		choices = spec.get("choices")
		if not isinstance(choices, list) or not choices:
			raise ValueError(f"search_space.{name}.choices must be a non-empty list")
		return {"type": "categorical", "choices": list(choices)}
	if "low" not in spec or "high" not in spec:
		raise ValueError(f"search_space.{name} needs `low` and `high`")
	low, high = spec["low"], spec["high"]
	if kind == "int":
		low, high = int(low), int(high)
	else:
		low, high = float(low), float(high)
	if low > high:
		raise ValueError(f"search_space.{name}: low ({low}) > high ({high})")
	parsed = {"type": kind, "low": low, "high": high}
	if spec.get("log"):
		if low <= 0:
			raise ValueError(f"search_space.{name}: log=True needs low > 0")
		parsed["log"] = True
	if "step" in spec:
		parsed["step"] = int(spec["step"]) if kind == "int" else float(spec["step"])
	return parsed


def suggest_params(trial, space: dict) -> dict:
	"""Ask an Optuna trial for one value per search-space parameter."""
	params = {}
	for name, spec in space.items():
		if spec["type"] == "int":
			kwargs = {}
			if spec.get("log"):
				kwargs["log"] = True
			if "step" in spec:
				kwargs["step"] = spec["step"]
			params[name] = trial.suggest_int(name, spec["low"], spec["high"], **kwargs)
		elif spec["type"] == "float":
			kwargs = {}
			if spec.get("log"):
				kwargs["log"] = True
			if "step" in spec:
				kwargs["step"] = spec["step"]
			params[name] = trial.suggest_float(
				name, spec["low"], spec["high"], **kwargs
			)
		else:
			params[name] = trial.suggest_categorical(name, spec["choices"])
	return params


def make_sampler(optuna, sampler: str, seed: int, trials: int):
	if sampler not in SAMPLERS:
		raise ValueError(f"sampler must be one of {SAMPLERS}, got {sampler!r}")
	if sampler == "random":
		return optuna.samplers.RandomSampler(seed=seed)
	# Default TPE uses 10 random startup trials, which would make a 5- or 10-trial
	# budget entirely random. Scale startup with the budget so TPE actually runs.
	n_startup = max(1, min(10, trials // 2))
	return optuna.samplers.TPESampler(seed=seed, n_startup_trials=n_startup)


def params_path(config: Config) -> Path:
	return Path(config.workdir) / config.params_file


def write_params(config: Config, params: dict) -> Path:
	path = params_path(config)
	path.write_text(json.dumps(params, indent=2) + "\n")
	return path


def run_baseline(
	config: Config,
	run_dir: Path,
	*,
	trials: int,
	sampler: str = "tpe",
	seed: int = 0,
	space: dict | None = None,
	echo=print,
) -> dict:
	"""Run `trials` Optuna evaluations and write the same run-folder files as `run`.

	Holdout is scored only for the original (untuned) file and the best trial.
	The editable file is never rewritten; only `params_file` changes.
	"""
	if trials < 1:
		raise ValueError(f"trials must be >= 1, got {trials}")
	optuna = require_optuna()
	optuna.logging.set_verbosity(optuna.logging.WARNING)
	apply_params_env(config)
	space = space if space is not None else load_search_space(config)
	path = params_path(config)
	original_params = path.read_text() if path.exists() else None
	name = Path(config.editable).name
	original_code = config.editable_path.read_text()

	records = [_untuned_baseline(config, run_dir, original_code, path, echo)]
	best = records[0]["best"]
	best_params = None
	best_step = 0

	study = optuna.create_study(
		direction="minimize" if config.goal == "min" else "maximize",
		sampler=make_sampler(optuna, sampler, seed, trials),
	)

	try:
		for step in range(1, trials + 1):
			step_dir = run_dir / "steps" / f"{step:03d}"
			step_dir.mkdir(parents=True, exist_ok=True)
			started = time.time()
			trial = study.ask()
			params = suggest_params(trial, space)
			write_params(config, params)
			_write(step_dir / name, original_code)
			_write(step_dir / config.params_file, json.dumps(params, indent=2) + "\n")
			result = evaluate(config)
			_save_logs(step_dir, result)

			if result.status == "ok" and result.score is not None:
				study.tell(trial, result.score)
			else:
				study.tell(trial, state=optuna.trial.TrialState.FAIL)

			kept = is_better(result.score, best, config.goal)
			status = (
				"kept"
				if kept
				else ("discarded" if result.status == "ok" else result.status)
			)
			if kept:
				best, best_params, best_step = result.score, params, step
				_write(run_dir / "best" / name, original_code)
				_write(
					run_dir / "best" / config.params_file,
					json.dumps(params, indent=2) + "\n",
				)

			record = {
				"step": step,
				"status": status,
				"score": result.score,
				"summary": _summarize(params),
				"params": params,
				"error": result.error,
				"best": best,
				"duration_s": round(time.time() - started, 1),
			}
			_append_log(run_dir, record)
			records.append(record)
			echo(
				f"trial {step}: {config.metric} {_fmt(record['score'])} [{record['status']}] "
				f"(best {_fmt(best)}) {record['summary']}"
			)
	finally:
		_restore_params(path, original_params)
		config.editable_path.write_text(original_code)

	return _finish_baseline(
		config,
		run_dir,
		records,
		best_params,
		best_step,
		sampler,
		seed,
		trials,
		echo,
	)


def _untuned_baseline(
	config: Config, run_dir: Path, code: str, path: Path, echo
) -> dict:
	"""Score the original editable file with no trial params (or the pre-existing file)."""
	step_dir = run_dir / "steps" / "000"
	name = Path(config.editable).name
	_write(step_dir / name, code)
	_write(run_dir / "best" / name, code)
	if path.exists():
		_write(step_dir / config.params_file, path.read_text())
		_write(run_dir / "best" / config.params_file, path.read_text())
	result = evaluate(config)
	_save_logs(step_dir, result)
	holdout = _holdout(config, step_dir) if result.status == "ok" else None
	record = {
		"step": 0,
		"status": "baseline",
		"score": result.score,
		"summary": "original file",
		"params": json.loads(path.read_text()) if path.exists() else None,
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


def _finish_baseline(
	config: Config,
	run_dir: Path,
	records: list[dict],
	best_params: dict | None,
	best_step: int,
	sampler: str,
	seed: int,
	trials: int,
	echo,
) -> dict:
	baseline = records[0]
	path = params_path(config)
	if best_params is not None:
		write_params(config, best_params)
	final_dir = run_dir / "final"
	final_dir.mkdir(exist_ok=True)
	rerun = evaluate(config)
	_save_logs(final_dir, rerun)
	holdout = _holdout(config, final_dir) if rerun.status == "ok" else None

	final = {
		"metric": config.metric,
		"goal": config.goal,
		"mode": "baseline",
		"sampler": sampler,
		"seed": seed,
		"trials": trials,
		"steps_tried": len(records) - 1,
		"kept_steps": [r["step"] for r in records if r["status"] == "kept"],
		"baseline": {"val": baseline["score"], "holdout": baseline.get("holdout")},
		"best": {
			"step": best_step,
			"val": records[-1]["best"],
			"val_rerun": rerun.score,
			"holdout": holdout,
			"params": best_params,
		},
	}
	(run_dir / "final.json").write_text(json.dumps(final, indent=2))
	(run_dir / "report.md").write_text(_report(config, records, final))

	echo(
		f"FINAL best {config.metric} {_fmt(final['best']['val'])} "
		f"(trial {best_step}, re-run {_fmt(rerun.score)})"
	)
	if config.holdout:
		echo(
			f"holdout {config.metric}: baseline {_fmt(final['baseline']['holdout'])} "
			f"-> best {_fmt(holdout)}"
		)
	echo(f"run folder: {run_dir}")
	if best_params is None and path.exists() and records[0].get("params") is None:
		path.unlink()
	return final


def _report(config: Config, records: list[dict], final: dict) -> str:
	b, f = final["baseline"], final["best"]
	lines = [
		f"# Baseline report: `{config.editable}`",
		"",
		f"Metric `{config.metric}` ({'lower' if config.goal == 'min' else 'higher'} is better), "
		f"Optuna `{final['sampler']}` sampler, seed `{final['seed']}`, {final['trials']} trials.",
		"",
		"| | validation | holdout |",
		"|---|---|---|",
		f"| baseline | {_fmt(b['val'])} | {_fmt(b['holdout'])} |",
		f"| best (trial {f['step']}) | {_fmt(f['val'])} (re-run {_fmt(f['val_rerun'])}) | {_fmt(f['holdout'])} |",
		"",
		"The holdout is scored only for the original file and the final best trial. "
		"Scores come from the same fixed `score` / `holdout` commands as an agent run.",
		"",
		"## Trials",
		"",
		"| trial | status | score | best | params |",
		"|---|---|---|---|---|",
	]
	for r in records:
		change = (r.get("summary") or "").replace("|", "\\|")
		lines.append(
			f"| {r['step']} | {r['status']} | {_fmt(r['score'])} | {_fmt(r['best'])} | {change} |"
		)
	return "\n".join(lines) + "\n"


def _summarize(params: dict) -> str:
	return ", ".join(f"{k}={v}" for k, v in params.items())


def _restore_params(path: Path, original: str | None) -> None:
	if original is None:
		if path.exists():
			path.unlink()
	else:
		path.write_text(original)


def prepare_baseline_run(config: Config) -> Path:
	"""Create a run folder, recording sampler-agnostic config like `start_run`."""
	return start_run(config)


def apply_params_env(config: Config) -> None:
	"""Point TUNER_PARAMS at the params file so the editable script can find it."""
	os.environ["TUNER_PARAMS"] = str(params_path(config).resolve())
