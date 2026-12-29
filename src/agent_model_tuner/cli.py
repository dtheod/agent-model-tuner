"""Command-line interface: `agent-model-tuner run|baseline -c tune.yaml`."""

import argparse
from pathlib import Path

from .config import load_config
from .loop import run_loop, start_run


def main(argv: list[str] | None = None) -> None:
	parser = argparse.ArgumentParser(
		prog="agent-model-tuner",
		description="An agent edits one file; a fixed scorer keeps only improvements.",
	)
	commands = parser.add_subparsers(dest="command", required=True)
	run = commands.add_parser("run", help="start or resume a tuning run")
	run.add_argument(
		"-c", "--config", required=True, help="path to the run's YAML config"
	)
	run.add_argument(
		"--resume",
		metavar="RUN_DIR",
		help="continue an earlier run folder (raise `iterations` to go further)",
	)
	baseline = commands.add_parser(
		"baseline",
		help="run an Optuna TPE or random-search baseline over a declared search space",
	)
	baseline.add_argument(
		"-c", "--config", required=True, help="path to the run's YAML config"
	)
	baseline.add_argument(
		"--trials",
		type=int,
		default=None,
		help="evaluation budget (default: `iterations` from the config)",
	)
	baseline.add_argument(
		"--sampler",
		choices=("tpe", "random"),
		default="tpe",
		help="Optuna sampler (default: tpe)",
	)
	baseline.add_argument(
		"--seed", type=int, default=0, help="sampler seed (default: 0)"
	)
	baseline.add_argument(
		"--space",
		metavar="FILE",
		help="search-space YAML; defaults to `search_space` in the config",
	)
	args = parser.parse_args(argv)

	config = load_config(args.config)
	if args.command == "run":
		run_dir = Path(args.resume) if args.resume else start_run(config)
		if args.resume and not (run_dir / "log.jsonl").exists():
			parser.error(f"{run_dir} is not a run folder (no log.jsonl)")
		try:
			run_loop(config, run_dir)
		except KeyboardInterrupt:
			raise SystemExit(
				f"\ninterrupted; best version restored. Resume with:\n  agent-model-tuner run -c {args.config} --resume {run_dir}"
			) from None
		return

	from .baseline import (
		apply_params_env,
		load_search_space,
		prepare_baseline_run,
		run_baseline,
	)

	try:
		space = load_search_space(config, args.space)
	except (OSError, ValueError) as e:
		parser.error(str(e))
	trials = config.iterations if args.trials is None else args.trials
	if trials < 1:
		parser.error("--trials must be >= 1")
	apply_params_env(config)
	run_dir = prepare_baseline_run(config)
	try:
		run_baseline(
			config,
			run_dir,
			trials=trials,
			sampler=args.sampler,
			seed=args.seed,
			space=space,
		)
	except KeyboardInterrupt:
		raise SystemExit(
			f"\ninterrupted; original params restored. Partial logs: {run_dir}"
		) from None
