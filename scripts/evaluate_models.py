"""Evaluate every stored prediction table with the common protocol (teanews.evaluation).

    python scripts/evaluate_models.py                  # test split
    python scripts/evaluate_models.py --split validation

Writes reports/models/comparison_<split>.md and metrics_<split>.json (aggregates only).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from teanews import evaluation, experiment  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test", choices=["validation", "test"])
ap.add_argument("--n-boot", type=int, default=1000)
a = ap.parse_args()

samples = experiment.load_samples()
ohlc = evaluation.load_ohlc()
preds = evaluation.load_predictions()
results = {}
for (model, seed), p in preds.groupby(["model", "seed"]):
    results.setdefault(model, []).append(evaluation.evaluate(p, samples, a.split, ohlc, n_boot=a.n_boot))
table = evaluation.write_report(results, experiment.REPORT_DIR, a.split)
print(table.to_string(index=False))
