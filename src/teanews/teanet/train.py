"""Training and inference of TEANet.

Paper settings (§5.2): batches of 32 mixed samples, Adam, initial learning rate 1e-3, exponential
decay with rate 0.96 every 100 steps (TensorFlow ``exponential_decay``, continuous). The paper does
not give the number of epochs nor the stopping rule: we train at most ``max_epochs`` epochs and
keep the weights with the best validation MCC (patience ``patience`` epochs).
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import matthews_corrcoef

from .. import config as C
from . import data as D
from .model import TEANet, teanet_loss, to_torch


@dataclass
class TrainConfig:
    seed: int = 0
    batch_size: int = 32
    lr: float = 1e-3
    decay_rate: float = 0.96
    decay_steps: int = 100
    max_epochs: int = 8
    patience: int = 3
    alpha_aux: float = 0.5
    grad_clip: float = 5.0
    use_text: bool = True
    use_price: bool = True
    d_model: int = 50
    n_heads: int = 5
    d_ff: int = 200
    n_layers: int = 1
    dropout: float = 0.1
    hidden: int = 100
    d_att: int = 100
    train_embeddings: bool = False
    threads: int = 8
    eval_batch_size: int = 256
    text_offset: int = 0          # 1 = same-day text: look-ahead sanity check only (see data.make_batch)
    # StockNet-faithful options (defaults = MT Newswires behaviour)
    variable_length: bool = False  # use samples["T"] (trading days in [td-4, td]) as sequence length
    require_eligible: bool = False  # keep only samples["eligible"] (every position has >= 1 message)
    aux_labels: str = "masked"     # "masked" (dead band NaN) or "sign" (StockNet auxiliary labels)
    msg_pool: str = "mean"         # "mean" or "target" (encoder output at the stock-symbol position)
    input_dropout: float = 0.0     # StockNet: 0.3
    log_test: bool = False         # DIAGNOSTIC: also record test accuracy/MCC each epoch (never used to select)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def predict(model: TEANet, md: D.ModelData, s: np.ndarray, j: np.ndarray, bs: int = 256,
            text_offset: int = 0, lengths: np.ndarray | None = None) -> np.ndarray:
    model.eval()
    out = np.empty(len(s), dtype=np.float32)
    with torch.no_grad():
        for a in range(0, len(s), bs):
            b = D.make_batch(md, s[a:a + bs], j[a:a + bs], with_text=model.use_text, text_offset=text_offset,
                             lengths=None if lengths is None else lengths[a:a + bs])
            logits = model(to_torch(b))["logits"]
            out[a:a + bs] = torch.softmax(logits, -1)[:, 1].numpy()
    return out


def _val_scores(p: np.ndarray, y: np.ndarray) -> dict:
    yhat = (p > 0.5).astype(int)
    return {"val_accuracy": float((yhat == y).mean()), "val_mcc": float(matthews_corrcoef(y, yhat))}


def train(md: D.ModelData, samples: pd.DataFrame, cfg: TrainConfig, log=print) -> tuple[TEANet, dict]:
    """Train on labelled train samples, early-stop on labelled validation samples."""
    set_seed(cfg.seed)
    torch.set_num_threads(cfg.threads)
    keep = samples["labelled"] & (samples["eligible"] if cfg.require_eligible and "eligible" in samples else True)
    tr = samples[(samples["split"] == "train") & keep]
    va = samples[(samples["split"] == "validation") & keep]
    s_tr, j_tr = D.sample_positions(md, tr)
    s_va, j_va = D.sample_positions(md, va)
    L_tr = tr["T"].to_numpy() if cfg.variable_length else None
    L_va = va["T"].to_numpy() if cfg.variable_length else None
    if cfg.log_test:
        te = samples[(samples["split"] == "test") & keep]
        s_te, j_te = D.sample_positions(md, te)
        L_te = te["T"].to_numpy() if cfg.variable_length else None
        y_te = te["label"].to_numpy().astype(int)
    y_va = va["label"].to_numpy().astype(int)

    model = TEANet(md.embeddings, d_model=cfg.d_model, n_heads=cfg.n_heads, d_ff=cfg.d_ff, n_layers=cfg.n_layers,
                   dropout=cfg.dropout, hidden=cfg.hidden, d_att=cfg.d_att, use_text=cfg.use_text,
                   use_price=cfg.use_price, train_embeddings=cfg.train_embeddings, msg_pool=cfg.msg_pool,
                   input_dropout=cfg.input_dropout)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=cfg.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: cfg.decay_rate ** (step / cfg.decay_steps))
    n_params = sum(p.numel() for p in params)
    log(f"  TEANet: {n_params:,} trainable parameters, {len(tr):,} train / {len(va):,} validation samples")

    history, best, best_state, bad, step = [], -math.inf, None, 0, 0
    rng = np.random.default_rng(cfg.seed)
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        t0, order, losses = time.time(), rng.permutation(len(s_tr)), []
        for a in range(0, len(order), cfg.batch_size):
            idx = order[a:a + cfg.batch_size]
            b = to_torch(D.make_batch(md, s_tr[idx], j_tr[idx], with_text=cfg.use_text, text_offset=cfg.text_offset,
                                      lengths=None if L_tr is None else L_tr[idx], aux_labels=cfg.aux_labels))
            loss, parts = teanet_loss(model(b), b["labels"], cfg.alpha_aux, b.get("lengths"))
            opt.zero_grad()
            loss.backward()
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step()
            sched.step()
            step += 1
            losses.append(float(loss.detach()))
        p_va = predict(model, md, s_va, j_va, cfg.eval_batch_size, cfg.text_offset, L_va)
        rec = {"epoch": epoch, "steps": step, "lr": opt.param_groups[0]["lr"], "train_loss": float(np.mean(losses)),
               "seconds": round(time.time() - t0, 1), **_val_scores(p_va, y_va)}
        if cfg.log_test:
            sc = _val_scores(predict(model, md, s_te, j_te, cfg.eval_batch_size, cfg.text_offset, L_te), y_te)
            rec.update(test_accuracy=sc["val_accuracy"], test_mcc=sc["val_mcc"])
        history.append(rec)
        log(f"  epoch {epoch}: loss {rec['train_loss']:.4f}  val acc {rec['val_accuracy']:.4f}  "
            f"val MCC {rec['val_mcc']:.4f}  lr {rec['lr']:.2e}  ({rec['seconds']}s)"
            + (f"  [test acc {rec['test_accuracy']:.4f} MCC {rec['test_mcc']:.4f}]" if cfg.log_test else ""))
        score = rec["val_mcc"]
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                log(f"  early stop (no validation MCC gain for {cfg.patience} epochs)")
                break
    model.load_state_dict(best_state)
    info = {"config": asdict(cfg), "n_params": n_params, "history": history,
            "best_epoch": int(np.argmax([h["val_mcc"] for h in history]) + 1), "best_val_mcc": best,
            "data_stats": md.stats}
    return model, info


def predict_samples(model: TEANet, md: D.ModelData, samples: pd.DataFrame, splits=("validation", "test"),
                    text_offset: int = 0, variable_length: bool = False) -> pd.DataFrame:
    """p_up for every sample (labelled or not) of the given splits."""
    s = samples[samples["split"].isin(splits)]
    si, sj = D.sample_positions(md, s)
    L = s["T"].to_numpy() if variable_length else None
    return s[["ticker", "date"]].assign(p_up=predict(model, md, si, sj, text_offset=text_offset, lengths=L))


def model_dir() -> Path:
    """Trained weights live in the repo's models/ folder on the platform (gitignored)."""
    d = Path(__file__).resolve().parents[3] / "models"
    d.mkdir(exist_ok=True)
    return d


def save_run(model: TEANet, info: dict, name: str, report_dir: Path) -> None:
    torch.save(model.state_dict(), model_dir() / f"{name}.pt")
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / f"{name}_training.json").write_text(json.dumps(info, indent=1, default=float))
