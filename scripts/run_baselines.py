"""Reference models (majority class, logistic regression on lagged prices) -> predictions cache.

    python scripts/run_baselines.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from teanews import baselines, evaluation, experiment  # noqa: E402

samples = experiment.load_samples()
md = experiment.load_model_data()
for name, pred in [("majority", baselines.majority(samples)), ("logistic_price", baselines.logistic_price(md, samples))]:
    print(name, "->", evaluation.save_predictions(pred, name, seed=0))
