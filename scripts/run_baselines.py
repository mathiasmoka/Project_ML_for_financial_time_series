"""Reference models (majority class, logistic regression on lagged prices) -> predictions cache.

    python scripts/run_baselines.py [--dataset bigdata22]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from teanews import baselines, evaluation, experiment  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="mtn", choices=experiment.DATASET_CHOICES,
                help="mtn = MT Newswires (default); bigdata22 / acl18 / cikm18 = public tweet benchmarks")
ap.add_argument("--tweet-rule", default="calendar", choices=["calendar", "strict"],
                help="external datasets only: tweet day -> slot rule (see external/stocknet_format.py)")
a = ap.parse_args()
ns = experiment.tag(a.dataset, a.tweet_rule)
samples = experiment.load_samples(ds=a.dataset, tweet_rule=a.tweet_rule)
md = experiment.load_model_data(ds=a.dataset, tweet_rule=a.tweet_rule)
for name, pred in [("majority", baselines.majority(samples)), ("logistic_price", baselines.logistic_price(md, samples))]:
    print(name, "->", evaluation.save_predictions(pred, name, seed=0, ns=ns))
