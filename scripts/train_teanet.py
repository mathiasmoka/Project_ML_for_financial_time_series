"""Train TEANet (paper configuration) and store its validation/test predictions.

    python scripts/train_teanet.py --seeds 0 1 2            # full model
    python scripts/train_teanet.py --seeds 0 --no-text       # paper's ablation "W/O text"
    python scripts/train_teanet.py --seeds 0 --no-price      # paper's ablation "W/O price"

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
ap.add_argument("--sanity-same-day-text", action="store_true",
                help="LOOK-AHEAD diagnostic: feed same-day news to check the text pipeline; never a model")
a = ap.parse_args()

name = a.name or "teanet" + ("_wo_text" if a.no_text else "") + ("_wo_price" if a.no_price else "")
if a.sanity_same_day_text:
    name = "SANITY_same_day_text" + ("_wo_price" if a.no_price else "")
if a.decay_steps != 100 and not a.name:
    name += f"_decay{a.decay_steps}"
samples = experiment.load_samples()
md = experiment.load_model_data(a.text_field)
for seed in a.seeds:
    t0 = time.time()
    cfg = TR.TrainConfig(seed=seed, use_text=not a.no_text, use_price=not a.no_price, max_epochs=a.max_epochs,
                         threads=a.threads, text_offset=1 if a.sanity_same_day_text else 0,
                         decay_steps=a.decay_steps)
    print(f"== {name} seed {seed}")
    model, info = TR.train(md, samples, cfg)
    pred = TR.predict_samples(model, md, samples, text_offset=cfg.text_offset)
    evaluation.save_predictions(pred, name, seed)
    info["minutes"] = round((time.time() - t0) / 60, 1)
    TR.save_run(model, info, f"{name}__seed{seed}", experiment.REPORT_DIR)
    print(f"   done in {info['minutes']} min, best epoch {info['best_epoch']}, best val MCC {info['best_val_mcc']:.4f}")
