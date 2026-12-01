"""Common evaluation of every model: same samples, same metrics, same trading rule.

A model is evaluated from a *prediction table* ``[ticker, date, p_up]`` (probability that the
target-day movement is a rise) covering the validation and/or test samples of ``splits.sample_index``
(all samples, labelled or not). Predictions are stored per run in
``~/.cache/teanet/predictions/<model>__seed<k>.parquet`` (they stay on the platform with the cache;
the metrics derived from them are aggregates and go to ``reports/models/``).

Metrics
-------
* Paper's metrics, on the **labelled** samples (|return| outside the ±0.5 % band):
  accuracy and Matthews correlation coefficient (MCC), with a 95 % interval from a bootstrap that
  resamples whole *dates* (stocks move together on a given day, so stock-days are not independent).
* Secondary, on the labelled samples: balanced accuracy, ROC AUC, log loss, share predicted "up".
* Breakdowns: by year, and by whether the lag window contains text.
* **All-days directional accuracy**: sign of the return on every sample, labelled or not.
* **Trading simulation** (paper §5.6, rule of Ding et al. 2020) on *all* samples, since the dead
  band is not known in advance. Prediction "up": buy at the open, sell at +2 % if the day's high
  reaches it, otherwise at the close. Prediction "down": short at the open, buy back at -1 % if
  the day's low reaches it, otherwise at the close. Equal weight across the stocks traded each
  day, no transaction costs, and the take-profit is assumed to fill whenever the daily range
  touches it (daily bars do not tell the order of high and low: optimistic).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, log_loss, matthews_corrcoef, roc_auc_score)

from . import config as C

PRED_DIR = "predictions"
LONG_TAKE_PROFIT = 0.02
SHORT_TAKE_PROFIT = 0.01
TRADING_DAYS = 252


# --- storage -------------------------------------------------------------------------------------
def _pred_dir(ns: str = "mtn") -> Path:
    """Predictions of the MT Newswires models sit at the root of predictions/ (historical layout);
    other datasets in predictions/<tag>/ (see experiment.tag)."""
    return C.cache_dir(PRED_DIR if ns == "mtn" else f"{PRED_DIR}/{ns}")


def save_predictions(pred: pd.DataFrame, model: str, seed: int = 0, ns: str = "mtn") -> Path:
    path = _pred_dir(ns) / f"{model}__seed{seed}.parquet"
    pred[["ticker", "date", "p_up"]].to_parquet(path, index=False)
    return path


def load_predictions(model: str | None = None, ns: str = "mtn") -> pd.DataFrame:
    frames = []
    for f in sorted(_pred_dir(ns).glob("*.parquet")):
        name, seed = f.stem.split("__seed")
        if model is None or name == model:
            frames.append(pd.read_parquet(f).assign(model=name, seed=int(seed)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# --- classification -----------------------------------------------------------------------------
def classification_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    yhat = (p > 0.5).astype(int)
    out = {"n": int(len(y)), "accuracy": float((yhat == y).mean()), "mcc": float(matthews_corrcoef(y, yhat)),
           "balanced_accuracy": float(balanced_accuracy_score(y, yhat)),
           "pred_up_share": float(yhat.mean()), "true_up_share": float(y.mean())}
    if len(np.unique(y)) == 2:
        out["auc"] = float(roc_auc_score(y, p)) if len(np.unique(p)) > 1 else 0.5
        out["log_loss"] = float(log_loss(y, p, labels=[0, 1]))
    return out


def bootstrap_by_date(df: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> dict:
    """95 % percentile intervals of accuracy and MCC, resampling dates with replacement."""
    rng = np.random.default_rng(seed)
    yhat = (df["p_up"].to_numpy() > 0.5).astype(int)
    y = df["label"].to_numpy().astype(int)
    codes, uniq = pd.factorize(df["date"])
    # per-date confusion counts -> resampled sums (fast: no per-sample loop)
    tp = np.bincount(codes, (yhat == 1) & (y == 1), len(uniq))
    tn = np.bincount(codes, (yhat == 0) & (y == 0), len(uniq))
    fp = np.bincount(codes, (yhat == 1) & (y == 0), len(uniq))
    fn = np.bincount(codes, (yhat == 0) & (y == 1), len(uniq))
    accs, mccs = [], []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        TP, TN, FP, FN = (w @ tp, w @ tn, w @ fp, w @ fn)
        accs.append((TP + TN) / max(TP + TN + FP + FN, 1))
        den = np.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
        mccs.append((TP * TN - FP * FN) / den if den > 0 else 0.0)
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return {"accuracy_ci95": q(accs), "mcc_ci95": q(mccs)}


# --- trading -------------------------------------------------------------------------------------
def load_ohlc() -> pd.DataFrame:
    """Split-adjusted open/high/low/close of the candidate stocks (cache built by build_data)."""
    f = sorted(C.cache_dir("prices").glob("equity_candidates_*.parquet"))[-1]
    px = pd.read_parquet(f, columns=["ticker", "date", "adj_open", "adj_high", "adj_low", "adj_close"])
    return px.rename(columns={"adj_open": "o", "adj_high": "h", "adj_low": "l", "adj_close": "c"})


def trade_returns(df: pd.DataFrame) -> pd.Series:
    """Per stock-day return of the paper's rule; df has p_up, o, h, l, c of the target day."""
    long = df["p_up"] > 0.5
    r_long = np.where(df["h"] >= df["o"] * (1 + LONG_TAKE_PROFIT), LONG_TAKE_PROFIT, df["c"] / df["o"] - 1)
    r_short = np.where(df["l"] <= df["o"] * (1 - SHORT_TAKE_PROFIT), SHORT_TAKE_PROFIT, 1 - df["c"] / df["o"])
    return pd.Series(np.where(long, r_long, r_short), index=df.index)


def trading_summary(df: pd.DataFrame) -> dict:
    """Equal-weight daily portfolio of all stock-day trades."""
    d = df.dropna(subset=["o", "h", "l", "c"])
    d = d[d["o"] > 0]
    r = trade_returns(d)
    daily = r.groupby(d["date"]).mean().sort_index()
    if daily.empty:
        return {}
    ann = daily.mean() * TRADING_DAYS
    vol = daily.std() * np.sqrt(TRADING_DAYS)
    curve = (1 + daily).cumprod()
    return {"n_trades": int(len(r)), "n_days": int(len(daily)), "hit_rate": float((r > 0).mean()),
            "mean_trade_return": float(r.mean()), "ann_return": float(ann), "ann_vol": float(vol),
            "sharpe": float(ann / vol) if vol > 0 else np.nan, "cum_return": float(curve.iloc[-1] - 1),
            "max_drawdown": float((curve / curve.cummax() - 1).min())}


# --- full evaluation -----------------------------------------------------------------------------
def evaluate(pred: pd.DataFrame, samples: pd.DataFrame, split: str = "test", ohlc: pd.DataFrame | None = None,
             n_boot: int = 1000) -> dict:
    """All metrics of one prediction table on one split."""
    s = samples[samples["split"] == split]
    df = s.merge(pred[["ticker", "date", "p_up"]], on=["ticker", "date"], how="inner")
    out: dict = {"split": split, "coverage": float(len(df) / max(len(s), 1))}
    lab = df[df["labelled"]]
    out["labelled"] = classification_metrics(lab["label"], lab["p_up"])
    out["labelled"].update(bootstrap_by_date(lab, n_boot=n_boot))
    if "eligible" in lab:  # StockNet protocol: samples with tweets on every day of the window
        el = lab[lab["eligible"]]
        if len(el):
            out["labelled_eligible"] = classification_metrics(el["label"], el["p_up"])
            out["labelled_eligible"].update(bootstrap_by_date(el, n_boot=n_boot))
    out["all_days_direction"] = classification_metrics((df["ret"] > 0).astype(int), df["p_up"])
    out["by_year"] = {int(y): classification_metrics(g["label"], g["p_up"]) for y, g in lab.groupby(lab["date"].dt.year)}
    out["by_text"] = {("with_text" if k else "without_text"): classification_metrics(g["label"], g["p_up"])
                      for k, g in lab.groupby("has_text")}
    if ohlc is not None:
        t = df.merge(ohlc, on=["ticker", "date"], how="left")
        out["trading"] = trading_summary(t)
        out["trading_always_long"] = trading_summary(t.assign(p_up=1.0))
    return out


def summarize_runs(results: dict[str, list[dict]]) -> pd.DataFrame:
    """One row per model: mean and std over seeds of the headline numbers."""
    rows = []
    for model, runs in results.items():
        def stat(fn):
            v = np.array([fn(r) for r in runs], dtype=float)
            return float(np.nanmean(v)), float(np.nanstd(v)) if len(v) > 1 else 0.0
        acc, acc_sd = stat(lambda r: r["labelled"]["accuracy"])
        mcc, mcc_sd = stat(lambda r: r["labelled"]["mcc"])
        auc, _ = stat(lambda r: r["labelled"].get("auc", np.nan))
        dacc, _ = stat(lambda r: r["all_days_direction"]["accuracy"])
        shp, _ = stat(lambda r: r.get("trading", {}).get("sharpe", np.nan))
        ann, _ = stat(lambda r: r.get("trading", {}).get("ann_return", np.nan))
        el_acc, _ = stat(lambda r: r.get("labelled_eligible", {}).get("accuracy", np.nan))
        el_mcc, _ = stat(lambda r: r.get("labelled_eligible", {}).get("mcc", np.nan))
        rows.append({"model": model, "runs": len(runs), "accuracy": acc, "accuracy_sd": acc_sd, "mcc": mcc,
                     "accuracy_eligible": el_acc, "mcc_eligible": el_mcc,
                     "mcc_sd": mcc_sd, "auc": auc, "all_days_accuracy": dacc, "trading_ann_return": ann,
                     "trading_sharpe": shp,
                     "mcc_ci95_first_run": runs[0]["labelled"]["mcc_ci95"]})
    return pd.DataFrame(rows).sort_values("mcc", ascending=False).reset_index(drop=True)


def md_table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def write_report(results: dict[str, list[dict]], out_dir: Path, split: str) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    table = summarize_runs(results)
    (out_dir / f"metrics_{split}.json").write_text(json.dumps(results, indent=1, default=float))
    fmt = table.copy()
    if fmt["accuracy_eligible"].isna().all():
        fmt = fmt.drop(columns=["accuracy_eligible", "mcc_eligible"])
    for c in ["accuracy", "accuracy_sd", "all_days_accuracy", "accuracy_eligible"]:
        if c in fmt:
            fmt[c] = (100 * fmt[c]).map("{:.2f}".format)
    for c in ["mcc", "mcc_sd", "auc", "trading_sharpe", "mcc_eligible"]:
        if c in fmt:
            fmt[c] = fmt[c].map("{:.4f}".format)
    fmt["trading_ann_return"] = (100 * fmt["trading_ann_return"]).map("{:.1f} %".format)
    fmt["mcc_ci95_first_run"] = fmt["mcc_ci95_first_run"].map(lambda v: f"[{v[0]:.3f}, {v[1]:.3f}]")
    md = [f"# Model comparison ({split} split)", "",
          "Accuracy and MCC on labelled samples (paper's protocol); mean (sd) over seeds. "
          "All-days accuracy = sign of the return on every sample. Trading = paper's rule on all samples, "
          "equal weight, no costs. Generated by scripts/evaluate_models.py.", "",
          md_table(fmt)]
    (out_dir / f"comparison_{split}.md").write_text("\n".join(md) + "\n")
    return table
