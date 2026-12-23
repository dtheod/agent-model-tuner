import json
import sys

import pytest

from agent_model_tuner import agent
from agent_model_tuner.config import Config
from agent_model_tuner.loop import run_loop, start_run

# Editable file: VALUE is written to out.txt. Fixed scorer: prints `loss <VALUE>`.
# Holdout scorer: prints `loss <VALUE * 10>`.
SCRIPT = "VALUE = {}\nopen('out.txt', 'w').write(str(VALUE))\n"


@pytest.fixture
def config(tmp_path) -> Config:
	(tmp_path / "model.py").write_text(SCRIPT.format(5.0))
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
	)


def fake_agent(monkeypatch, replies: list[str]) -> list[str]:
	"""Replace the model with canned replies; returns the prompts it was sent."""
	prompts, replies = [], iter(replies)

	def ask(prompt, config):
		prompts.append(prompt)
		return next(replies)

	monkeypatch.setattr(agent, "ask", ask)
	return prompts


def reply(value, summary="change"):
	return f"CHANGE: {summary}\n```python\n{SCRIPT.format(value)}```"


def read_log(run_dir):
	return [
		json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines()
	]


def test_keeps_only_improvements_and_reports_holdout(config, monkeypatch, tmp_path):
	prompts = fake_agent(
		monkeypatch, [reply(3.0, "lower"), reply(9.0, "higher"), "no code"]
	)
	run_dir = start_run(config)

	final = run_loop(config, run_dir, echo=lambda _: None)

	assert [r["status"] for r in read_log(run_dir)] == [
		"baseline",
		"kept",
		"discarded",
		"no_proposal",
	]
	assert "VALUE = 3.0" in (tmp_path / "model.py").read_text()  # best left on disk
	assert final["baseline"] == {"val": 5.0, "holdout": 50.0}
	assert final["best"] == {"step": 1, "val": 3.0, "val_rerun": 3.0, "holdout": 30.0}
	assert (run_dir / "best" / "model.py").read_text() == SCRIPT.format(3.0)
	assert (run_dir / "steps" / "002" / "model.py").exists()
	assert (
		"| best (step 1) | 3 (re-run 3) | 30 |" in (run_dir / "report.md").read_text()
	)
	# history reaches the agent; holdout scores never do
	assert "- step 2 [discarded] 9: higher" in prompts[2]
	assert all("50" not in p and "30" not in p for p in prompts)


def test_failed_candidate_is_restored_and_error_fed_back(config, monkeypatch, tmp_path):
	broken = "CHANGE: break it\n```python\nraise RuntimeError('boom')\n```"
	prompts = fake_agent(monkeypatch, [broken, reply(4.0), reply(4.5)])
	run_dir = start_run(config)

	run_loop(config, run_dir, echo=lambda _: None)

	statuses = [r["status"] for r in read_log(run_dir)]
	assert statuses == ["baseline", "run_failed", "kept", "discarded"]
	assert "RuntimeError: boom" in prompts[1]


def test_resume_continues_with_history(config, monkeypatch, tmp_path):
	fake_agent(monkeypatch, [reply(4.0, "first"), reply(6.0, "second"), reply(1.0)])
	run_dir = start_run(config)
	config.iterations = 2
	run_loop(config, run_dir, echo=lambda _: None)

	(tmp_path / "model.py").write_text("garbage from an interrupted step")
	prompts = fake_agent(monkeypatch, [reply(2.0, "third")])
	config.iterations = 3
	final = run_loop(config, run_dir, echo=lambda _: None)

	assert [r["step"] for r in read_log(run_dir)] == [0, 1, 2, 3]
	assert (
		"- step 1 [kept] 4: first" in prompts[0]
		and "- step 2 [discarded] 6: second" in prompts[0]
	)
	assert "VALUE = 4.0" in prompts[0]  # resumed from the best version, not the garbage
	assert final["best"]["val"] == 2.0


def test_min_delta_discards_tiny_improvements_for_minimize(
	config, monkeypatch, tmp_path
):
	config.min_delta = 0.5
	fake_agent(
		monkeypatch,
		[
			reply(4.6, "tiny drop"),
			reply(4.5, "exact threshold"),
			reply(4.0, "clear win"),
		],
	)
	run_dir = start_run(config)

	final = run_loop(config, run_dir, echo=lambda _: None)

	assert [r["status"] for r in read_log(run_dir)] == [
		"baseline",
		"discarded",  # 5.0 -> 4.6 improves by 0.4 < 0.5
		"kept",  # 5.0 -> 4.5 improves by exactly 0.5
		"kept",  # 4.5 -> 4.0 improves by 0.5
	]
	assert final["best"]["val"] == 4.0
	assert "VALUE = 4.0" in (tmp_path / "model.py").read_text()


def test_min_delta_discards_tiny_improvements_for_maximize(
	config, monkeypatch, tmp_path
):
	config.goal = "max"
	config.min_delta = 0.5
	fake_agent(
		monkeypatch,
		[reply(5.4, "tiny rise"), reply(5.5, "exact threshold"), reply(5.5, "tie")],
	)
	run_dir = start_run(config)

	final = run_loop(config, run_dir, echo=lambda _: None)

	assert [r["status"] for r in read_log(run_dir)] == [
		"baseline",
		"discarded",
		"kept",
		"discarded",
	]
	assert final["best"]["val"] == 5.5
	assert "VALUE = 5.5" in (tmp_path / "model.py").read_text()


def test_default_min_delta_still_keeps_tiny_improvements(config, monkeypatch, tmp_path):
	assert config.min_delta == 0.0
	fake_agent(
		monkeypatch, [reply(4.999, "tiny drop"), reply(4.999, "tie"), reply(6.0)]
	)
	run_dir = start_run(config)

	final = run_loop(config, run_dir, echo=lambda _: None)

	assert [r["status"] for r in read_log(run_dir)] == [
		"baseline",
		"kept",
		"discarded",
		"discarded",
	]
	assert final["best"]["val"] == 4.999


def test_resume_applies_min_delta_from_current_config(config, monkeypatch, tmp_path):
	fake_agent(monkeypatch, [reply(4.0, "first"), reply(3.8, "small second")])
	run_dir = start_run(config)
	config.iterations = 2
	run_loop(config, run_dir, echo=lambda _: None)
	assert [r["status"] for r in read_log(run_dir)] == ["baseline", "kept", "kept"]

	prompts = fake_agent(
		monkeypatch, [reply(3.6, "below threshold"), reply(3.2, "enough")]
	)
	config.iterations = 4
	config.min_delta = 0.5
	final = run_loop(config, run_dir, echo=lambda _: None)

	assert [r["status"] for r in read_log(run_dir)] == [
		"baseline",
		"kept",
		"kept",
		"discarded",  # 3.8 -> 3.6 improves by 0.2 < 0.5
		"kept",  # 3.8 -> 3.2 improves by 0.6
	]
	assert "VALUE = 3.8" in prompts[0]
	assert "by at least 0.5" in prompts[0]
	assert final["best"]["val"] == 3.2


def test_interrupt_restores_best_version(config, monkeypatch, tmp_path):
	def ask(prompt, cfg):
		if "- step 1" in prompt:
			(tmp_path / "model.py").write_text("half-written candidate")
			raise KeyboardInterrupt
		return reply(4.0)

	monkeypatch.setattr(agent, "ask", ask)
	with pytest.raises(KeyboardInterrupt):
		run_loop(config, start_run(config), echo=lambda _: None)
	assert (tmp_path / "model.py").read_text() == SCRIPT.format(4.0)
