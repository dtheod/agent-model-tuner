"""EDITABLE: the only file the agent rewrites.

Trains on the train split and writes predictions for the val and holdout splits to
predictions/<split>.json. It does not compute the score; score.py does.
"""

import json
import os
from pathlib import Path

import data

K = 1  # number of neighbours

# Optional HPO params written by `agent-model-tuner baseline`. Absent during a
# normal agent run, so the default K above is used unless the agent edits this file.
_params_path = Path(os.environ.get("TUNER_PARAMS", "params.json"))
if _params_path.exists():
	K = int(json.loads(_params_path.read_text())["K"])


def predict(x: float, train_x: list[float], train_y: list[float]) -> float:
	nearest = sorted(range(len(train_x)), key=lambda i: abs(train_x[i] - x))[:K]
	return sum(train_y[i] for i in nearest) / len(nearest)


train_x, train_y = data.features("train"), data.labels("train")
Path("predictions").mkdir(exist_ok=True)
for split in ("val", "holdout"):
	preds = [predict(x, train_x, train_y) for x in data.features(split)]
	Path(f"predictions/{split}.json").write_text(json.dumps(preds))
