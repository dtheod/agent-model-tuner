"""FIXED: the scorer. Not editable by the agent.

Usage: python score.py <split>   (split = val | holdout)
Prints exactly one metric line: `rmse <number>`.
"""

import json
import math
import sys
from pathlib import Path

import data

split = sys.argv[1]
preds = json.loads(Path(f"predictions/{split}.json").read_text())
truth = data.labels(split)
if len(preds) != len(truth):
	sys.exit(f"expected {len(truth)} predictions for {split}, got {len(preds)}")
print(
	f"rmse {math.sqrt(sum((p - t) ** 2 for p, t in zip(preds, truth, strict=True)) / len(truth)):.6f}"
)
