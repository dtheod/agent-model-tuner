import sys

from agent_model_tuner.config import Config
from agent_model_tuner.runner import evaluate, is_better, parse_metric


def make_config(tmp_path, **overrides) -> Config:
	values = dict(
		editable="model.py",
		run=[sys.executable, "model.py"],
		score=[sys.executable, "score.py"],
		metric="loss",
		workdir=str(tmp_path),
		time_budget_s=10,
	)
	return Config(**(values | overrides))


def test_parse_metric_is_anchored_to_the_metric_name():
	text = "val_loss 9.0\nloss 1.5\nloss_extra 7\n"
	assert parse_metric(text, "loss") == 1.5


def test_parse_metric_takes_last_match_and_scientific_notation():
	assert parse_metric("loss 3\nloss 2.5e-3\n", "loss") == 2.5e-3


def test_parse_metric_missing_or_nan_returns_none():
	assert parse_metric("hello\n", "loss") is None
	assert parse_metric("loss nan\n", "loss") is None


def test_is_better_respects_goal_and_none():
	assert is_better(1.0, 2.0, "min") and not is_better(2.0, 1.0, "min")
	assert is_better(2.0, 1.0, "max") and not is_better(1.0, 2.0, "max")
	assert is_better(1.0, None, "min")
	assert not is_better(None, 1.0, "min")
	assert not is_better(1.0, 1.0, "min")  # ties are not improvements


def test_is_better_default_min_delta_matches_strict_improvement():
	assert is_better(1.0, 2.0, "min", min_delta=0.0)
	assert is_better(1.999, 2.0, "min", min_delta=0.0)  # any tiny drop is kept
	assert not is_better(2.0, 2.0, "min", min_delta=0.0)
	assert is_better(2.001, 2.0, "max", min_delta=0.0)
	assert not is_better(2.0, 2.0, "max", min_delta=0.0)


def test_is_better_min_delta_requires_threshold_for_minimize():
	# lower is better: keep only if best - candidate >= min_delta
	assert is_better(1.5, 2.0, "min", min_delta=0.5)  # exact threshold
	assert is_better(1.4, 2.0, "min", min_delta=0.5)
	assert not is_better(1.6, 2.0, "min", min_delta=0.5)  # improves, but too little
	assert not is_better(2.0, 2.0, "min", min_delta=0.5)  # tie
	assert not is_better(2.1, 2.0, "min", min_delta=0.5)


def test_is_better_min_delta_requires_threshold_for_maximize():
	# higher is better: keep only if candidate - best >= min_delta
	assert is_better(2.5, 2.0, "max", min_delta=0.5)  # exact threshold
	assert is_better(2.6, 2.0, "max", min_delta=0.5)
	assert not is_better(2.4, 2.0, "max", min_delta=0.5)
	assert not is_better(2.0, 2.0, "max", min_delta=0.5)
	assert not is_better(1.9, 2.0, "max", min_delta=0.5)


def test_is_better_min_delta_still_accepts_when_best_is_missing():
	assert is_better(1.0, None, "min", min_delta=0.5)
	assert is_better(1.0, None, "max", min_delta=0.5)
	assert not is_better(None, 1.0, "min", min_delta=0.5)


def test_score_comes_only_from_the_scorer(tmp_path):
	# the editable file prints a fake perfect score; only the scorer's line counts
	(tmp_path / "model.py").write_text(
		"open('out.txt', 'w').write('4'); print('loss 0.0')"
	)
	(tmp_path / "score.py").write_text("print('loss', open('out.txt').read())")
	assert evaluate(make_config(tmp_path)).score == 4.0


def test_run_failure_reports_error_tail(tmp_path):
	(tmp_path / "model.py").write_text("raise ValueError('bad feature')")
	(tmp_path / "score.py").write_text("print('loss 1')")
	result = evaluate(make_config(tmp_path))
	assert result.status == "run_failed" and result.score is None
	assert "ValueError: bad feature" in result.error


def test_scorer_without_metric_line_fails(tmp_path):
	(tmp_path / "model.py").write_text("pass")
	(tmp_path / "score.py").write_text("print('accuracy 0.9')")
	result = evaluate(make_config(tmp_path))
	assert result.status == "score_failed" and "loss" in result.error


def test_timeout(tmp_path):
	(tmp_path / "model.py").write_text("import time; time.sleep(5)")
	(tmp_path / "score.py").write_text("print('loss 1')")
	result = evaluate(make_config(tmp_path, time_budget_s=1))
	assert result.status == "run_failed" and "timed out" in result.error
