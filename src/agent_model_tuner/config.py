"""Run configuration, loaded from a YAML file."""

import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class AgentConfig:
	"""Which model proposes edits and how it is reached.

	Attributes:
		backend: "anthropic" (Messages API) or "claude-code" (`claude -p`).
		model: Model name passed to the backend.
	"""

	backend: str = "anthropic"
	model: str = "claude-opus-5-5"

	def __post_init__(self):
		if self.backend not in ("anthropic", "claude-code"):
			raise ValueError(
				f"agent.backend must be 'anthropic' or 'claude-code', got {self.backend!r}"
			)


@dataclass
class Config:
	"""All settings for one tuning run.

	Attributes:
		editable: The only file the agent may rewrite (relative to workdir).
		run: Command that trains with the editable file and writes predictions.
		score: Fixed command that scores the predictions and prints `<metric> <value>`.
		metric: Name of the metric printed by `score` (and `holdout`).
		goal: "min" or "max".
		min_delta: Minimum validation improvement required to keep a candidate.
			`0.0` (default) keeps the original rule: any strict improvement is kept.
			A positive value is a Ladder-style acceptance threshold.
		holdout: Optional fixed command scoring an untouched split. Run only for the
			baseline and the final best; never shown to the agent.
		iterations: Number of proposals to try.
		time_budget_s: Timeout in seconds for each command.
		instructions: Task description and guidance for the agent.
		workdir: Directory the commands run in (relative to the config file).
		runs_dir: Where run logs are written (relative to the config file).
		agent: The backend and model that propose edits.
	"""

	editable: str
	run: list[str]
	score: list[str]
	metric: str
	goal: str = "min"
	min_delta: float = 0.0
	holdout: list[str] | None = None
	iterations: int = 10
	time_budget_s: int = 600
	instructions: str = ""
	workdir: str = "."
	runs_dir: str = "tuner_runs"
	agent: AgentConfig = field(default_factory=AgentConfig)

	def __post_init__(self):
		if self.goal not in ("min", "max"):
			raise ValueError(f"goal must be 'min' or 'max', got {self.goal!r}")
		try:
			self.min_delta = float(self.min_delta)
		except (TypeError, ValueError) as e:
			raise ValueError(
				f"min_delta must be a non-negative number, got {self.min_delta!r}"
			) from e
		if self.min_delta < 0 or math.isnan(self.min_delta):
			raise ValueError(
				f"min_delta must be a non-negative number, got {self.min_delta!r}"
			)
		if isinstance(self.agent, dict):
			self.agent = AgentConfig(**self.agent)

	@property
	def editable_path(self) -> Path:
		return Path(self.workdir) / self.editable


def load_config(path: str | Path) -> Config:
	"""Load a Config from YAML, resolving workdir and runs_dir against the file's folder."""
	path = Path(path)
	config = Config(**yaml.safe_load(path.read_text()))
	config.workdir = str((path.parent / config.workdir).resolve())
	config.runs_dir = str((path.parent / config.runs_dir).resolve())
	return config
