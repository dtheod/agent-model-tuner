# agent-model-tuner

[![CI](https://github.com/dtheod/agent-model-tuner/actions/workflows/ci.yml/badge.svg)](https://github.com/dtheod/agent-model-tuner/actions/workflows/ci.yml)

An agent that changes code, runs experiments and keeps the best tuned model.

Each round, a model (Claude by default) proposes **one** change to a single editable
file. The tuner runs it, scores it with a **fixed scorer the agent cannot see or
change**, and keeps the change only if the score improves. Otherwise the previous best
is restored.

```
          ┌──────────────────────────────────────────────────────┐
          ▼                                                      │
 agent proposes one change ──► run (train + predict) ──► fixed scorer ──► keep if better,
 (sees best code + all past                                                else restore
  attempts and their errors)
                                                   after the last step: re-run the best and
                                                   score the untouched holdout
```

Inspired by [agent-tune](https://github.com/khuyentran1401/agent-tune). Differences:

- **Separate fixed scorer.** The editable file only trains and writes predictions. The
  score comes from a different command, so the agent cannot report its own score.
- **Holdout check.** An optional second scorer runs only on the baseline and the final
  best. Its result is never shown to the agent, so it reveals overfitting to the
  validation split.
- **Attempt history.** The agent sees every previous attempt: its one-line description,
  score, kept / discarded / failed, and the error text when a run crashed. This keeps it
  from repeating failed ideas.
- **Run folder and resume.** Each run saves every candidate, prompt, reply and command
  output, plus a `log.jsonl`, `final.json` and `report.md`. Interrupted or finished runs
  can be resumed.

## Install

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
# as a dev dependency of a project (recommended)
uv add --dev "agent-model-tuner @ git+https://github.com/dtheod/agent-model-tuner"
# or, while developing the tuner itself, from a local checkout
uv add --dev --editable ../agent-model-tuner
# or as a global CLI
uv tool install git+https://github.com/dtheod/agent-model-tuner
```

## Quick start

```bash
cp -r template my_task
agent-model-tuner run -c my_task/tune.yaml
```

The template is a small, dependency-free regression task. `data.py` holds the data,
`train.py` is the editable file, and `score.py` is the scorer. When the run ends,
`train.py` holds the best version found. Every attempt is in
`my_task/tuner_runs/<run_id>/`.

## Setting up a project

You provide three things:

| Piece | Role | Who may change it |
|---|---|---|
| editable file (e.g. `train.py`) | Trains, then writes predictions for the validation **and** holdout splits to disk. Prints nothing the tuner relies on. | the agent |
| `score` command | Reads the validation predictions and prints exactly one line `<metric> <number>`. | nobody |
| `holdout` command (optional) | Same as `score`, but for an untouched split. | nobody |

Keep the scorer and the data-loading code outside the editable file, and keep the
split definitions fixed. For time-dependent data, put the holdout **after** the
validation period.

### Config (`tune.yaml`)

Paths are relative to the config file.

```yaml
editable: train.py                          # the only file the agent rewrites
run: ["uv", "run", "python", "train.py"]    # trains + writes predictions
score: ["uv", "run", "python", "score.py", "val"]
holdout: ["uv", "run", "python", "score.py", "holdout"]   # optional
metric: hitrate_at_3                        # name on the scorer's output line
goal: max                                   # min | max
iterations: 10                              # proposals to try
time_budget_s: 600                          # timeout per command
workdir: .                                  # where commands run
runs_dir: tuner_runs                        # where run folders go

agent:
  backend: anthropic                        # anthropic | claude-code
  model: claude-opus-5-5

instructions: |
  What the task is, what the agent may change, and what it must not do
  (e.g. "never read validation or holdout labels", "keep each run under 5 minutes").
```

Inside a uv project, use `uv run python ...` in the commands so they run in the
project's environment. A bare `python` uses whichever interpreter is first on `PATH`.

## Backends

| backend | how it calls Claude | credentials | billing |
|---|---|---|---|
| `anthropic` (default) | Messages API, streaming, effort `high`, server-side refusal fallback enabled for models that support it | `ant auth login`, or set `ANTHROPIC_API_KEY` | API usage |
| `claude-code` | `claude -p` with all tools disabled (text in, text out) | your Claude Code login | your Claude plan |

Each proposal sends the whole editable file plus the attempt history and receives the
whole rewritten file back. Cost grows with the file size and the number of iterations.

## Run folder

```
tuner_runs/<run_id>/
  config.yaml        the configuration used
  log.jsonl          one record per step (step 0 = baseline): status, score, best, change, error
  best/<editable>    best version so far
  steps/NNN/         candidate code, prompt.txt, reply.txt, run/score stdout+stderr
  final/             output of re-running the best version
  final.json         baseline vs best on validation (and re-run) and holdout
  report.md          summary table of all steps
```

Step statuses: `baseline`, `kept`, `discarded` (ran but did not improve), `run_failed`,
`score_failed`, `no_proposal` (the reply had no code block).

To resume after an interruption (Ctrl-C restores the best version first), or to
continue a finished run, raise `iterations` and run:

```bash
agent-model-tuner run -c tune.yaml --resume tuner_runs/<run_id>
```

Add `tuner_runs/` to your project's `.gitignore`.

## Caveats

- **The agent's code runs on your machine without a sandbox**, with your user's
  permissions. Read `steps/NNN/<editable>` and the final file before trusting or
  committing them.
- The scorer stops the agent from *reporting* a fake score. It cannot stop code that
  reads labels it should not use. State the rules in `instructions`, keep labels out of
  easy reach, and treat a large validation-vs-holdout gap as a warning sign.
- Every comparison uses the same validation split, so after many iterations the
  validation score is optimistic. Judge the result by the holdout.
- Ties do not count as improvements. Noisy metrics can still produce lucky "wins", so
  use a large enough validation split or a seeded training run.

## CI

GitHub Actions runs lint and tests on pull requests and on pushes to `main`.
The workflow uses [setup-uv](https://github.com/astral-sh/setup-uv), installs from
`uv.lock` with the `dev` extra, checks Ruff, and runs pytest on Python 3.11, 3.12,
3.13, and 3.15 (`requires-python` is `>=3.11`). uv caching is enabled.

Tests mock the agent backend. They do not call Anthropic or Claude Code, and they
do not need `ANTHROPIC_API_KEY` or network access. CI unsets `ANTHROPIC_API_KEY`
so a missing key cannot hide a live-API dependency. There are currently no tests
that need credentials; if one is added later, skip it under CI when the key is
absent.

Reproduce the same checks locally:

```bash
uv sync --locked --extra dev
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

## Development

```bash
uv sync --extra dev
uv run pytest
uv run ruff check . && uv run ruff format --check .
```
