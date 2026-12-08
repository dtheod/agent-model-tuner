"""FIXED: the data. Not editable by the agent.

A small synthetic 1-D regression problem with train / val / holdout splits.
Replace with loading your real data when you copy this template.
"""

import math
import random

SIZES = {"train": 300, "val": 150, "holdout": 150}


def _split(name: str) -> tuple[list[float], list[float]]:
	rng = random.Random(f"agent-model-tuner-{name}")
	xs = [rng.uniform(-3, 3) for _ in range(SIZES[name])]
	ys = [math.sin(2 * x) + 0.3 * x + rng.gauss(0, 0.2) for x in xs]
	return xs, ys


def features(split: str) -> list[float]:
	return _split(split)[0]


def labels(split: str) -> list[float]:
	"""Only train labels may be used for training; val/holdout labels belong to score.py."""
	return _split(split)[1]
