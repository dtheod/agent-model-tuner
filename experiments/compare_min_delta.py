"""Seeded comparison of keep-if-better (`min_delta=0`) vs a Ladder-style threshold.

Uses the repository template regression task and a mock proposer, so no LLM API key
is required. Both conditions see the same fixed list of candidate `train.py` files.

Example:
	uv run python experiments/compare_min_delta.py --seed 42 --iterations 48 --min-delta 0.002
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import tempfile
from pathlib import Path

from agent_model_tuner import agent
from agent_model_tuner.config import Config
from agent_model_tuner.loop import run_loop, start_run

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "template"

CANDIDATE = '''"""Seeded mock candidate. Trains on the train split only."""

import json
import random
from pathlib import Path

import data

K = {k}
WEIGHTED = {weighted}
NOISE = {noise}
SEED = {seed}


def predict(x: float, train_x: list[float], train_y: list[float]) -> float:
	nearest = sorted(range(len(train_x)), key=lambda i: abs(train_x[i] - x))[:K]
	if WEIGHTED:
		weights = [1.0 / (abs(train_x[i] - x) + 1e-9) for i in nearest]
		pred = sum(w * train_y[i] for w, i in zip(weights, nearest)) / sum(weights)
	else:
		pred = sum(train_y[i] for i in nearest) / len(nearest)
	if NOISE:
		rng = random.Random(f"{{SEED}}-{{x:.12f}}")
		pred += rng.gauss(0.0, NOISE)
	return pred


train_x, train_y = data.features("train"), data.labels("train")
Path("predictions").mkdir(exist_ok=True)
for split in ("val", "holdout"):
	preds = [predict(x, train_x, train_y) for x in data.features(split)]
	Path(f"predictions/{{split}}.json").write_text(json.dumps(preds))
'''


def candidate_code(k: int, weighted: bool, noise: float, seed: int) -> str:
	return CANDIDATE.format(k=k, weighted=weighted, noise=noise, seed=seed)


def make_proposals(seed: int, iterations: int) -> list[tuple[str, str]]:
	"""Return a fixed list of (summary, train.py source) pairs."""
	rng = random.Random(seed)
	proposals = []
	for _ in range(iterations):
		k = rng.randint(1, 40)
		weighted = rng.random() < 0.5
		noise = rng.choice([0.0, 0.0, 0.01, 0.02, 0.03, 0.05])
		cand_seed = rng.randint(0, 10**9)
		summary = f"K={k} weighted={weighted} noise={noise} seed={cand_seed}"
		proposals.append((summary, candidate_code(k, weighted, noise, cand_seed)))
	return proposals


def install_mock_agent(proposals: list[tuple[str, str]]) -> None:
	replies = iter(
		f"CHANGE: {summary}\n```python\n{code}```" for summary, code in proposals
	)

	def ask(prompt, config):
		return next(replies)

	agent.ask = ask


def prepare_workdir(workdir: Path) -> None:
	for name in ("data.py", "score.py", "train.py"):
		shutil.copy(TEMPLATE / name, workdir / name)


def run_condition(
	workdir: Path,
	proposals: list[tuple[str, str]],
	*,
	iterations: int,
	min_delta: float,
) -> dict:
	prepare_workdir(workdir)
	install_mock_agent(proposals)
	config = Config(
		editable="train.py",
		run=[sys.executable, "train.py"],
		score=[sys.executable, "score.py", "val"],
		holdout=[sys.executable, "score.py", "holdout"],
		metric="rmse",
		goal="min",
		min_delta=min_delta,
		iterations=iterations,
		time_budget_s=60,
		workdir=str(workdir),
		runs_dir=str(workdir / "tuner_runs"),
		instructions="Seeded mock search; train labels only.",
	)
	run_dir = start_run(config)
	final = run_loop(config, run_dir, echo=lambda _: None)
	records = [
		json.loads(line)
		for line in (run_dir / "log.jsonl").read_text().splitlines()
		if line.strip()
	]
	return {
		"min_delta": min_delta,
		"run_dir": str(run_dir),
		"accepted_steps": final["kept_steps"],
		"n_accepted": len(final["kept_steps"]),
		"baseline_val": final["baseline"]["val"],
		"baseline_holdout": final["baseline"]["holdout"],
		"final_val": final["best"]["val"],
		"final_val_rerun": final["best"]["val_rerun"],
		"final_holdout": final["best"]["holdout"],
		"best_step": final["best"]["step"],
		"val_trajectory": [r["best"] for r in records],
		"records": [
			{
				"step": r["step"],
				"status": r["status"],
				"score": r["score"],
				"best": r["best"],
				"summary": r.get("summary"),
			}
			for r in records
		],
	}


def fmt(value: float | None) -> str:
	return "n/a" if value is None else f"{value:.6f}"


def print_condition(title: str, result: dict) -> None:
	print(f"## {title}")
	print(f"min_delta: {result['min_delta']}")
	print(f"accepted steps: {result['accepted_steps']} ({result['n_accepted']} kept)")
	print(
		f"baseline val/holdout: {fmt(result['baseline_val'])} / {fmt(result['baseline_holdout'])}"
	)
	print(
		f"final val (re-run) / holdout: {fmt(result['final_val'])} "
		f"({fmt(result['final_val_rerun'])}) / {fmt(result['final_holdout'])}"
	)
	print("val trajectory: " + ", ".join(fmt(v) for v in result["val_trajectory"]))
	print("steps:")
	for row in result["records"]:
		print(
			f"  {row['step']:3d} {row['status']:<12} score={fmt(row['score'])} "
			f"best={fmt(row['best'])} {row['summary']}"
		)
	print()


def main(argv: list[str] | None = None) -> None:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--seed", type=int, default=42)
	parser.add_argument("--iterations", type=int, default=48)
	parser.add_argument("--min-delta", type=float, default=0.002)
	parser.add_argument(
		"--output",
		type=Path,
		help="optional JSON path for the full comparison result",
	)
	args = parser.parse_args(argv)

	proposals = make_proposals(args.seed, args.iterations)
	with (
		tempfile.TemporaryDirectory(prefix="min-delta-off-") as off_dir,
		tempfile.TemporaryDirectory(prefix="min-delta-on-") as on_dir,
	):
		off = run_condition(
			Path(off_dir),
			proposals,
			iterations=args.iterations,
			min_delta=0.0,
		)
		on = run_condition(
			Path(on_dir),
			proposals,
			iterations=args.iterations,
			min_delta=args.min_delta,
		)

	print(
		f"seed={args.seed} iterations={args.iterations} "
		f"threshold_on_min_delta={args.min_delta}"
	)
	print(f"shared candidate list: {len(proposals)} proposals")
	print()
	print_condition("threshold off (min_delta=0)", off)
	print_condition(f"threshold on (min_delta={args.min_delta})", on)
	print("## comparison")
	print(
		f"accepted: {off['n_accepted']} -> {on['n_accepted']} "
		f"(delta {on['n_accepted'] - off['n_accepted']})"
	)
	print(
		f"final val: {fmt(off['final_val'])} -> {fmt(on['final_val'])} "
		f"(delta {on['final_val'] - off['final_val']:+.6f}; lower is better)"
	)
	print(
		f"final holdout: {fmt(off['final_holdout'])} -> {fmt(on['final_holdout'])} "
		f"(delta {on['final_holdout'] - off['final_holdout']:+.6f}; lower is better)"
	)

	if args.output:
		args.output.write_text(
			json.dumps(
				{
					"seed": args.seed,
					"iterations": args.iterations,
					"min_delta_on": args.min_delta,
					"proposals": [summary for summary, _ in proposals],
					"off": off,
					"on": on,
				},
				indent=2,
			)
			+ "\n"
		)


if __name__ == "__main__":
	main()
