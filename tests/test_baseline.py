import json
import sys
from pathlib import Path

import pytest

from agent_model_tuner.baseline import (
	load_search_space,
	make_sampler,
	require_optuna,
	run_baseline,
)
from agent_model_tuner.config import Config, load_config
from agent_model_tuner.loop import start_run

optuna = pytest.importorskip("optuna")

# Editable file reads VALUE from params.json (default 5) and writes it to out.txt.
# Fixed scorer prints `loss <VALUE>`. Holdout prints `loss <VALUE * 10>`.
SCRIPT = """\
import json
from pathlib import Path
params = Path("params.json")
value = json.loads(params.read_text())["VALUE"] if params.exists() else 5.0
open("out.txt", "w").write(str(value))
"""


@pytest.fixture
def config(tmp_path) -> Config:
	(tmp_path / "model.py").write_text(SCRIPT)
	(tmp_path / "score.py").write_text("print('loss', float(open('out.txt').read()))")
	(tmp_path / "holdout.py").write_text(
		"print('loss', 10 * float(open('out.txt').read()))"
	)
	return Config(
		editable="model.py",
		run=[sys.executable, "model.py"],
		score=[sys.executable, "score.py"],
		holdout=[sys.executable, "holdout.py"],
		metric="loss",
		goal="min",
		iterations=3,
		time_budget_s=10,
		workdir=str(tmp_path),
		runs_dir=str(tmp_path / "runs"),
		search_space={"VALUE": {"type": "int", "low": 1, "high": 4}},
	)


def read_log(run_dir):
	return [
		json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines()
	]


def test_search_space_from_config_and_file(config, tmp_path):
	space = load_search_space(config)
	assert space["VALUE"] == {"type": "int", "low": 1, "high": 4}

	path = tmp_path / "space.yaml"
	path.write_text("VALUE:\n  type: int\n  low: 2\n  high: 3\n")
	assert load_search_space(config, path)["VALUE"]["low"] == 2


def test_search_space_rejects_missing_and_invalid(config, tmp_path):
	config.search_space = None
	with pytest.raises(ValueError, match="search space"):
		load_search_space(config)
	with pytest.raises(ValueError, match="type"):
		load_search_space(
			config, _write_space(tmp_path, "VALUE:\n  low: 1\n  high: 2\n")
		)
	with pytest.raises(ValueError, match="low"):
		load_search_space(
			config,
			_write_space(tmp_path, "VALUE:\n  type: int\n  low: 5\n  high: 1\n"),
		)


def _write_space(tmp_path, text: str) -> Path:
	path = tmp_path / "bad.yaml"
	path.write_text(text)
	return path


def test_tpe_startup_scales_with_budget():
	sampler = make_sampler(optuna, "tpe", seed=0, trials=10)
	assert isinstance(sampler, optuna.samplers.TPESampler)
	assert sampler._n_startup_trials == 5
	assert isinstance(
		make_sampler(optuna, "random", seed=0, trials=10),
		optuna.samplers.RandomSampler,
	)


def test_baseline_logs_val_per_trial_and_holdout_only_for_best(config, tmp_path):
	run_dir = start_run(config)
	final = run_baseline(
		config, run_dir, trials=4, sampler="random", seed=0, echo=lambda _: None
	)

	records = read_log(run_dir)
	assert records[0]["status"] == "baseline"
	assert records[0]["score"] == 5.0
	assert records[0]["holdout"] == 50.0
	assert [r["step"] for r in records] == [0, 1, 2, 3, 4]
	assert all("holdout" not in r for r in records[1:])
	assert all(r["score"] is not None for r in records[1:])
	assert all(1 <= r["params"]["VALUE"] <= 4 for r in records[1:])

	assert final["mode"] == "baseline"
	assert final["sampler"] == "random"
	assert final["baseline"] == {"val": 5.0, "holdout": 50.0}
	assert final["best"]["val"] == min(r["score"] for r in records)
	assert final["best"]["holdout"] == 10 * final["best"]["val"]
	assert final["best"]["params"]["VALUE"] == final["best"]["val"]
	assert (run_dir / "report.md").exists()
	assert "Optuna `random`" in (run_dir / "report.md").read_text()
	# best params left on disk; original editable file unchanged
	assert (
		json.loads((tmp_path / "params.json").read_text())["VALUE"]
		== final["best"]["params"]["VALUE"]
	)
	assert (tmp_path / "model.py").read_text() == SCRIPT
	# holdout stdout exists for baseline and final, not for intermediate trials
	assert (run_dir / "steps" / "000" / "holdout.stdout").exists()
	assert (run_dir / "final" / "holdout.stdout").exists()
	assert not (run_dir / "steps" / "001" / "holdout.stdout").exists()


def test_tpe_and_random_are_seed_reproducible(config, tmp_path):
	def run(sampler, name):
		run_dir = tmp_path / "runs" / name
		run_dir.mkdir(parents=True)
		run_baseline(
			config,
			run_dir,
			trials=3,
			sampler=sampler,
			seed=7,
			echo=lambda _: None,
		)
		return [r.get("params") for r in read_log(run_dir)[1:]]

	assert run("tpe", "tpe-a") == run("tpe", "tpe-b")
	assert run("random", "rand-a") == run("random", "rand-b")


def test_failed_trial_is_logged_and_search_continues(config, tmp_path):
	(tmp_path / "model.py").write_text(
		SCRIPT + "\nif value == 1:\n	raise RuntimeError('bad VALUE')\n"
	)
	config.search_space = {"VALUE": {"type": "categorical", "choices": [1, 3]}}
	run_dir = start_run(config)
	final = run_baseline(
		config, run_dir, trials=6, sampler="random", seed=1, echo=lambda _: None
	)
	statuses = [r["status"] for r in read_log(run_dir)]
	assert "run_failed" in statuses
	assert final["best"]["val"] == 3.0


def test_load_config_accepts_search_space(tmp_path):
	path = tmp_path / "tune.yaml"
	path.write_text(
		"editable: train.py\n"
		"run: [python, train.py]\n"
		"score: [python, score.py]\n"
		"metric: rmse\n"
		"search_space:\n"
		"  K:\n"
		"    type: int\n"
		"    low: 1\n"
		"    high: 8\n"
	)
	config = load_config(path)
	assert config.search_space["K"]["high"] == 8
	assert config.params_file == "params.json"


def test_require_optuna_is_available():
	assert require_optuna() is optuna
