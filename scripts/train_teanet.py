"""Train TEANet (paper configuration) and store its validation/test predictions.

    python scripts/train_teanet.py --seeds 0 1 2            # full model
    python scripts/train_teanet.py --seeds 0 --no-text       # paper's ablation "W/O text"
    python scripts/train_teanet.py --seeds 0 --no-price      # paper's ablation "W/O price"
    python scripts/train_teanet.py --dataset bigdata22 --seeds 0 1 2 3 4 --max-epochs 30 --patience 8

Weights -> models/<name>__seed<k>.pt (platform, gitignored); training curves ->
reports/models/<name>__seed<k>_training.json; predictions -> ~/.cache/teanet/predictions/.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from teanews import evaluation, experiment  # noqa: E402
from teanews.teanet import train as TR  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[0])
ap.add_argument("--no-text", action="store_true")
ap.add_argument("--no-price", action="store_true")
ap.add_argument("--max-epochs", type=int, default=8)
ap.add_argument("--decay-steps", type=int, default=100,
                help="LR x0.96 every N steps (paper: 100). Larger = slower decay; recorded in the run name")
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--text-field", default="headline", choices=["headline", "headline_lead"])
ap.add_argument("--name", default=None)
ap.add_argument("--patience", type=int, default=3)
ap.add_argument("--glove", default=None, choices=["6B", "twitter"])
ap.add_argument("--stocknet-protocol", action="store_true",
                help="StockNet DataPipe protocol: variable length T (trading days in [td-4, td]), only "
                     "samples with tweets on every day, sign auxiliary labels, message vector at the stock "
                     "symbol, input dropout 0.3")
ap.add_argument("--log-test", action="store_true",
                help="DIAGNOSTIC: record test scores at every epoch (never used for selection); run named DIAG_*")
ap.add_argument("--all-samples", action="store_true",
                help="with --stocknet-protocol: keep every labelled sample (TEANet's 26,614 targets) instead "
                     "of StockNet DataPipe's 'tweets on every day' filter")
ap.add_argument("--dataset", default="mtn", choices=experiment.DATASET_CHOICES,
                help="mtn = MT Newswires (default); bigdata22 / acl18 / cikm18 = public tweet benchmarks")
ap.add_argument("--tweet-rule", default="calendar", choices=["calendar", "strict", "paper", "stocknet"],
                help="SLOT datasets: tweet day -> slot rule (calendar/strict); --dataset stocknet: price "
                     "feature set (paper = eq. 10-11, stocknet = StockNet preprocessed); default paper")
ap.add_argument("--sanity-same-day-text", action="store_true",
                help="LOOK-AHEAD diagnostic: feed same-day news to check the text pipeline; never a model")
a = ap.parse_args()
if a.dataset == "stocknet" and a.tweet_rule in ("calendar", "strict"):
    a.tweet_rule = "paper"

name = a.name or "teanet" + ("_wo_text" if a.no_text else "") + ("_wo_price" if a.no_price else "")
if a.sanity_same_day_text:
    name = "SANITY_same_day_text" + ("_wo_price" if a.no_price else "")
if a.decay_steps != 100 and not a.name:
    name += f"_decay{a.decay_steps}"
ns = experiment.tag(a.dataset, a.tweet_rule)
samples = experiment.load_samples(ds=a.dataset, tweet_rule=a.tweet_rule)
md = experiment.load_model_data(a.text_field, ds=a.dataset, tweet_rule=a.tweet_rule, glove=a.glove)
sn = dict(variable_length=True, require_eligible=not a.all_samples, aux_labels="sign", msg_pool="target",
          input_dropout=0.3) if a.stocknet_protocol else {}
if a.stocknet_protocol and not a.name:
    name += "_teanetproto" if a.all_samples else "_snproto"
if a.log_test and not a.name:
    name = "DIAG_" + name
for seed in a.seeds:
    t0 = time.time()
    cfg = TR.TrainConfig(seed=seed, use_text=not a.no_text, use_price=not a.no_price, max_epochs=a.max_epochs,
                         threads=a.threads, text_offset=1 if a.sanity_same_day_text else 0,
                         decay_steps=a.decay_steps, patience=a.patience, log_test=a.log_test, **sn)
    print(f"== {name} seed {seed} [{ns}]")
    model, info = TR.train(md, samples, cfg)
    pred = TR.predict_samples(model, md, samples, text_offset=cfg.text_offset, variable_length=cfg.variable_length)
    evaluation.save_predictions(pred, name, seed, ns=ns)
    info["minutes"] = round((time.time() - t0) / 60, 1)
    info["dataset"] = ns
    run_name = f"{name}__seed{seed}" if a.dataset == "mtn" else f"{ns}__{name}__seed{seed}"
    TR.save_run(model, info, run_name, experiment.report_dir(a.dataset, a.tweet_rule))
    print(f"   done in {info['minutes']} min, best epoch {info['best_epoch']}, best val MCC {info['best_val_mcc']:.4f}")
