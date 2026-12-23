"""Run a candidate and score it with the fixed scorer.

The editable file is opaque here: `run` trains and writes predictions, and the score
is read only from the separate `score` command, so the editable file cannot report
its own score.
"""

import re
import subprocess
from dataclasses import dataclass, field

from .config import Config

ERROR_TAIL_CHARS = 1500


@dataclass
class CommandResult:
	ok: bool
	stdout: str = ""
	stderr: str = ""
	error: str | None = None  # short reason when not ok


@dataclass
class Evaluation:
	"""Outcome of running and scoring one version of the editable file."""

	score: float | None
	status: str  # "ok" | "run_failed" | "score_failed"
	error: str | None = None
	logs: dict[str, CommandResult] = field(default_factory=dict)


def run_command(command: list[str], config: Config) -> CommandResult:
	"""Run one command in the workdir with the time budget."""
	try:
		result = subprocess.run(
			command,
			cwd=config.workdir,
			capture_output=True,
			text=True,
			timeout=config.time_budget_s,
			check=False,
		)
	except subprocess.TimeoutExpired as e:
		return CommandResult(
			False,
			_text(e.stdout),
			_text(e.stderr),
			f"timed out after {config.time_budget_s}s",
		)
	if result.returncode != 0:
		tail = (result.stderr or result.stdout)[-ERROR_TAIL_CHARS:]
		return CommandResult(
			False,
			result.stdout,
			result.stderr,
			f"exit code {result.returncode}\n{tail}",
		)
	return CommandResult(True, result.stdout, result.stderr)


def parse_metric(text: str, metric: str) -> float | None:
	"""Return the value from the last line that is exactly `<metric> <number>`."""
	number = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
	matches = re.findall(
		rf"^\s*{re.escape(metric)}\s+({number})\s*$", text, re.MULTILINE
	)
	return float(matches[-1]) if matches else None


def score_with(
	command: list[str], config: Config
) -> tuple[float | None, CommandResult]:
	result = run_command(command, config)
	value = parse_metric(result.stdout, config.metric) if result.ok else None
	if result.ok and value is None:
		result.ok = False
		result.error = f"scorer printed no line `{config.metric} <number>`"
	return value, result


def evaluate(config: Config) -> Evaluation:
	"""Run the editable file, then score it on the validation split."""
	run = run_command(config.run, config)
	if not run.ok:
		return Evaluation(None, "run_failed", run.error, {"run": run})
	value, score = score_with(config.score, config)
	if value is None:
		return Evaluation(
			None, "score_failed", score.error, {"run": run, "score": score}
		)
	return Evaluation(value, "ok", None, {"run": run, "score": score})


def is_better(
	candidate: float | None,
	best: float | None,
	goal: str,
	min_delta: float = 0.0,
) -> bool:
	"""Return whether `candidate` should replace `best`.

	With the default `min_delta` of 0, any strict improvement is kept and ties
	are discarded. A positive `min_delta` is a Ladder-style threshold: the
	candidate must improve on `best` by at least that amount, in the direction
	implied by `goal` (`min` = lower is better, `max` = higher is better).
	"""
	if candidate is None:
		return False
	if best is None:
		return True
	improvement = (best - candidate) if goal == "min" else (candidate - best)
	if min_delta <= 0:
		return improvement > 0
	return improvement >= min_delta


def _text(value: str | bytes | None) -> str:
	if isinstance(value, bytes):
		return value.decode(errors="replace")
	return value or ""
