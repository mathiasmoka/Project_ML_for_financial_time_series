"""Build the sample index and the chronological split (train 2016-2022, validation 2023,
test 2024 -> 2026-11), then the model-ready arrays (tokens, GloVe vocabulary).

    python scripts/make_splits.py [--refresh]
    python scripts/make_splits.py --dataset bigdata22 [--tweet-rule strict]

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
ap.add_argument("--dataset", default="mtn", choices=experiment.DATASET_CHOICES,
                help="mtn = MT Newswires (default); bigdata22 / acl18 / cikm18 = public tweet benchmarks")
ap.add_argument("--tweet-rule", default="calendar", choices=["calendar", "strict", "paper", "stocknet"],
                help="SLOT datasets: tweet day -> slot rule (calendar/strict); --dataset stocknet: price "
                     "feature set (paper = eq. 10-11, stocknet = StockNet preprocessed); default paper")
a = ap.parse_args()
if a.dataset == "stocknet" and a.tweet_rule in ("calendar", "strict"):
    a.tweet_rule = "paper"
experiment.load_samples(refresh=a.refresh, ds=a.dataset, tweet_rule=a.tweet_rule)
md = experiment.load_model_data(a.text_field, refresh=a.refresh, ds=a.dataset, tweet_rule=a.tweet_rule)
print("model data:", md.stats)
