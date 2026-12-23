import subprocess

from agent_model_tuner import agent
from agent_model_tuner.config import AgentConfig, Config


def make_config(**overrides) -> Config:
	values = dict(
		editable="train.py",
		run=["python", "train.py"],
		score=["python", "score.py"],
		metric="rmse",
		goal="min",
		instructions="Be good.",
	)
	return Config(**(values | overrides))


def test_parse_reply_extracts_summary_and_last_code_block():
	reply = "Thinking...\nCHANGE: use k=5\n```python\nold\n```\nfinal:\n```python\nK = 5\n```\n"
	proposal = agent.parse_reply(reply)
	assert proposal.summary == "use k=5"
	assert proposal.code == "K = 5\n"


def test_parse_reply_without_code_block_is_none():
	assert agent.parse_reply("CHANGE: nothing\nno code here") is None


def test_prompt_contains_code_best_history_and_instructions():
	attempts = [
		{"step": 1, "status": "kept", "score": 0.5, "summary": "k=3", "error": None},
		{
			"step": 2,
			"status": "run_failed",
			"score": None,
			"summary": "use numpy",
			"error": "ModuleNotFoundError: numpy",
		},
	]
	prompt = agent.build_prompt("K = 3\n", 0.5, attempts, make_config())
	assert "minimize the metric `rmse`" in prompt
	assert "Current best rmse: 0.5" in prompt
	assert "<train.py>\nK = 3\n\n</train.py>" in prompt
	assert "- step 1 [kept] 0.5: k=3" in prompt
	assert "error: ModuleNotFoundError: numpy" in prompt
	assert "Be good." in prompt


def test_prompt_without_history():
	prompt = agent.build_prompt("x", None, [], make_config(goal="max"))
	assert "(none yet)" in prompt and "maximize" in prompt and "unknown" in prompt
	assert "strictly improves" in prompt


def test_prompt_mentions_min_delta_when_configured():
	prompt = agent.build_prompt("x", 0.5, [], make_config(min_delta=0.02))
	assert "improves the current best rmse by at least 0.02" in prompt


def test_claude_code_backend_command(monkeypatch):
	calls = {}

	def fake_run(command, **kwargs):
		calls["command"], calls["input"] = command, kwargs["input"]
		return subprocess.CompletedProcess(command, 0, stdout="reply", stderr="")

	monkeypatch.setattr(agent.subprocess, "run", fake_run)
	config = make_config(
		agent=AgentConfig(backend="claude-code", model="claude-opus-5-5")
	)
	assert agent.ask("the prompt", config) == "reply"
	assert calls["command"][:2] == ["claude", "-p"]
	assert (
		calls["command"][calls["command"].index("--tools") + 1] == ""
	)  # no tools: text in, text out
	assert calls["command"][-2:] == ["--model", "claude-opus-5-5"]
	assert calls["input"] == "the prompt"
