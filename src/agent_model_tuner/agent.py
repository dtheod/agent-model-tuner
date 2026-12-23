"""The agent: given the best version so far and past attempts, propose one rewrite.

Backends are text-in / text-out. The agent never sees the scorer or holdout results.
"""

import re
import subprocess
from dataclasses import dataclass

from .config import Config

PROMPT = """You are tuning `{editable}` to {direction} the metric `{metric}` ({better} is better).
`{editable}` is run with `{run}`; then a separate, fixed scorer that you cannot see or change computes `{metric}` from what it produced.
{acceptance}

Task:
{instructions}

Current best {metric}: {best}

Previous attempts, oldest first (scores are {metric}):
{history}

Current best version of `{editable}`:
<{editable}>
{code}
</{editable}>

Propose ONE focused change that is likely to improve {metric}. Learn from the attempts above: do not repeat a discarded idea, and if an attempt failed, either fix the cause or try something else.

Reply in exactly this format:
CHANGE: <one-line description of the change>
```
<the COMPLETE new {editable}>
```"""


@dataclass
class Proposal:
	summary: str
	code: str


def format_history(attempts: list[dict]) -> str:
	"""Render past attempts (log records) as lines for the prompt."""
	lines = []
	for a in attempts:
		score = f"{a['score']:.6g}" if a.get("score") is not None else "n/a"
		line = f"- step {a['step']} [{a['status']}] {score}: {a.get('summary') or '(no description)'}"
		if a.get("error"):
			error = " ".join(a["error"].split())[-400:]
			line += f"\n  error: {error}"
		lines.append(line)
	return "\n".join(lines) or "(none yet)"


def build_prompt(
	code: str, best: float | None, attempts: list[dict], config: Config
) -> str:
	return PROMPT.format(
		editable=config.editable,
		direction="minimize" if config.goal == "min" else "maximize",
		better="lower" if config.goal == "min" else "higher",
		metric=config.metric,
		run=" ".join(config.run),
		instructions=config.instructions.strip() or "(none)",
		best=f"{best:.6g}" if best is not None else "unknown (the baseline failed)",
		history=format_history(attempts),
		code=code,
		acceptance=_acceptance_rule(config),
	)


def _acceptance_rule(config: Config) -> str:
	if config.min_delta > 0:
		return (
			f"A candidate is kept only if it improves the current best {config.metric} "
			f"by at least {config.min_delta:g}."
		)
	return f"A candidate is kept only if it strictly improves the current best {config.metric}."


def parse_reply(text: str) -> Proposal | None:
	"""Extract the change summary and the last fenced code block from a reply."""
	blocks = re.findall(r"```[^\n]*\n(.*?)```", text, re.DOTALL)
	if not blocks:
		return None
	summary = re.search(r"^\s*CHANGE:\s*(.+)$", text, re.MULTILINE)
	return Proposal(
		summary.group(1).strip() if summary else "", blocks[-1].rstrip() + "\n"
	)


def ask(prompt: str, config: Config) -> str:
	"""Send the prompt to the configured backend and return the raw reply."""
	backend = {"anthropic": ask_anthropic, "claude-code": ask_claude_code}[
		config.agent.backend
	]
	return backend(prompt, config.agent.model)


# Models that accept server-side refusal fallbacks (`fallbacks: "default"`).
FALLBACK_MODELS = {
	"claude-fable-5-2",
	"claude-fable-5-1",
	"claude-opus-5-5",
	"claude-opus-5",
	"claude-sonnet-5-5",
}


def ask_anthropic(prompt: str, model: str) -> str:
	"""Call the Messages API. Credentials: `ant auth login` or ANTHROPIC_API_KEY."""
	import anthropic

	extra = (
		{"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
		if model in FALLBACK_MODELS
		else {}
	)
	client = anthropic.Anthropic()
	# Streaming: replies contain a whole file, which can be long.
	with client.beta.messages.stream(
		model=model,
		max_tokens=64000,
		output_config={"effort": "high"},
		messages=[{"role": "user", "content": prompt}],
		**extra,
	) as stream:
		message = stream.get_final_message()
	if message.stop_reason == "refusal":
		return ""
	return "".join(block.text for block in message.content if block.type == "text")


def ask_claude_code(prompt: str, model: str) -> str:
	"""Call Claude Code headless (`claude -p`) with all tools disabled."""
	command = [
		"claude",
		"-p",
		"--output-format",
		"text",
		"--tools",
		"",
		"--no-session-persistence",
	]
	if model:
		command += ["--model", model]
	result = subprocess.run(
		command, input=prompt, capture_output=True, text=True, check=False
	)
	if result.returncode != 0:
		raise RuntimeError(
			f"`claude -p` failed (exit {result.returncode}): {result.stderr.strip()[-1000:]}"
		)
	return result.stdout
