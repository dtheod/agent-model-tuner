import math

import pytest

from agent_model_tuner.config import Config, load_config


def make_config(**overrides) -> Config:
	values = dict(
		editable="train.py",
		run=["python", "train.py"],
		score=["python", "score.py"],
		metric="rmse",
	)
	return Config(**(values | overrides))


def test_min_delta_defaults_to_zero():
	assert make_config().min_delta == 0.0


def test_min_delta_accepts_int_and_numeric_string():
	assert make_config(min_delta=1).min_delta == 1.0
	assert make_config(min_delta="0.25").min_delta == 0.25


def test_negative_or_nan_min_delta_is_rejected():
	with pytest.raises(ValueError, match="min_delta"):
		make_config(min_delta=-0.01)
	with pytest.raises(ValueError, match="min_delta"):
		make_config(min_delta=math.nan)
	with pytest.raises(ValueError, match="min_delta"):
		make_config(min_delta="nope")


def test_load_config_reads_optional_min_delta(tmp_path):
	path = tmp_path / "tune.yaml"
	path.write_text(
		"editable: train.py\n"
		"run: [python, train.py]\n"
		"score: [python, score.py]\n"
		"metric: rmse\n"
		"min_delta: 0.01\n"
	)
	assert load_config(path).min_delta == 0.01

	path.write_text(
		"editable: train.py\n"
		"run: [python, train.py]\n"
		"score: [python, score.py]\n"
		"metric: rmse\n"
	)
	assert load_config(path).min_delta == 0.0
