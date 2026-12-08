"""Command-line interface: `agent-model-tuner run -c tune.yaml [--resume RUN_DIR]`."""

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
	args = parser.parse_args(argv)

	config = load_config(args.config)
	run_dir = Path(args.resume) if args.resume else start_run(config)
	if args.resume and not (run_dir / "log.jsonl").exists():
		parser.error(f"{run_dir} is not a run folder (no log.jsonl)")
	try:
		run_loop(config, run_dir)
	except KeyboardInterrupt:
		raise SystemExit(
			f"\ninterrupted; best version restored. Resume with:\n  agent-model-tuner run -c {args.config} --resume {run_dir}"
		) from None
