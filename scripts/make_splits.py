"""Build the sample index and the chronological split (train 2016-2022, validation 2023,
test 2024 -> 2026-11), then the model-ready arrays (tokens, GloVe vocabulary).

    python scripts/make_splits.py [--refresh]

Outputs: ~/.cache/teanet/research/samples.parquet, ~/.cache/teanet/model_data/*.npz (platform only)
and reports/models/splits.json (aggregates).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from teanews import experiment  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--refresh", action="store_true")
ap.add_argument("--text-field", default="headline", choices=["headline", "headline_lead"])
a = ap.parse_args()
experiment.load_samples(refresh=a.refresh)
md = experiment.load_model_data(a.text_field, refresh=a.refresh)
print("model data:", md.stats)
