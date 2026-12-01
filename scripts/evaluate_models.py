"""Evaluate every stored prediction table with the common protocol (teanews.evaluation).

    python scripts/evaluate_models.py                  # test split
    python scripts/evaluate_models.py --split validation
    python scripts/evaluate_models.py --dataset bigdata22 [--tweet-rule strict]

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
ap.add_argument("--dataset", default="mtn", choices=experiment.DATASET_CHOICES,
                help="mtn = MT Newswires (default); bigdata22 / acl18 / cikm18 = public tweet benchmarks")
ap.add_argument("--tweet-rule", default="calendar", choices=["calendar", "strict", "paper", "stocknet"],
                help="SLOT datasets: tweet day -> slot rule (calendar/strict); --dataset stocknet: price "
                     "feature set (paper = eq. 10-11, stocknet = StockNet preprocessed); default paper")
a = ap.parse_args()
if a.dataset == "stocknet" and a.tweet_rule in ("calendar", "strict"):
    a.tweet_rule = "paper"

ns = experiment.tag(a.dataset, a.tweet_rule)
rdir = experiment.report_dir(a.dataset, a.tweet_rule)
samples = experiment.load_samples(ds=a.dataset, tweet_rule=a.tweet_rule)
ohlc = experiment.load_ohlc(a.dataset, a.tweet_rule)
preds = evaluation.load_predictions(ns=ns)
results = {}
for (model, seed), p in preds.groupby(["model", "seed"]):
    results.setdefault(model, []).append(evaluation.evaluate(p, samples, a.split, ohlc, n_boot=a.n_boot))
# look-ahead diagnostics (SANITY_*) are kept out of the model comparison
models = {k: v for k, v in results.items() if not k.startswith(("SANITY", "DIAG"))}
sanity = {k: v for k, v in results.items() if k.startswith(("SANITY", "DIAG"))}
table = evaluation.write_report(models, rdir, a.split)
print(table.to_string(index=False))
if sanity:
    st = evaluation.write_report(sanity, rdir / "sanity", a.split)
    print("\nDiagnostics (SANITY_* look-ahead, DIAG_* test-logging runs; not models):")
    print(st.to_string(index=False))
