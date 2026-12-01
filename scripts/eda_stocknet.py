"""EDA of the ORIGINAL StockNet dataset (= TEANet's dataset 1), before training any deep model.

    python scripts/eda_stocknet.py            # -> reports/stocknet/eda.md and eda.json

Questions:
1. Is the data what we think it is? (price features, tweet timing vs the close, sample counts
   against StockNet's published 20,339 / 2,555 / 3,720)
2. Is the test period representative? (regime, label balance, stock composition, by month)
3. How predictable is the target with transparent models? Price-only logistic regression and
   TF-IDF + logistic regression on the window's tweets give a floor for what a deep model should
   reach. Look-ahead diagnostics (same-day tweets, after-close tweets) measure how much of a high
   score could come from timing rather than from forecasting.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from teanews import experiment  # noqa: E402

OUT = ROOT / "reports" / "stocknet"
PUBLISHED = {"train": 20339, "validation": 2555, "test": 3720}  # Xu & Cohen (2018), section 5


def scores(y, p) -> dict:
    y = np.asarray(y, int)
    yh = (np.asarray(p) > 0.5).astype(int)
    return {"n": int(len(y)), "acc": round(float((yh == y).mean()), 4), "mcc": round(float(matthews_corrcoef(y, yh)), 4),
            "auc": round(float(roc_auc_score(y, p)), 4) if len(set(y)) == 2 else None,
            "pred_up": round(float(yh.mean()), 3)}


def fit_eval(Xtr, ytr, Xs: dict, ys: dict, C=1.0) -> dict:
    clf = LogisticRegression(C=C, max_iter=3000)
    clf.fit(Xtr, ytr)
    return {k: scores(ys[k], clf.predict_proba(Xs[k])[:, 1]) for k in Xs}


def main() -> None:
    t = experiment.load_tables("stocknet", "paper")
    s = experiment.load_samples(ds="stocknet", tweet_rule="paper")
    panel, msgs = t["panel"], t["messages"]
    res: dict = {}

    # --- 1. data checks ----------------------------------------------------------------------------
    sn = experiment.load_tables("stocknet", "stocknet")["panel"]
    m = panel.merge(sn[["ticker", "date", "pa_close", "pa_high", "pa_low"]], on=["ticker", "date"], suffixes=("", "_sn"))
    res["price_features"] = {
        "corr_high_paper_vs_stocknet": round(float(m["pa_high"].corr(m["pa_high_sn"])), 3),
        "corr_low_paper_vs_stocknet": round(float(m["pa_low"].corr(m["pa_low_sn"])), 3),
        "corr_close_return_vs_stocknet_dollar_change": round(float(m["pa_close"].corr(m["pa_close_sn"])), 3),
        "median_abs_gap_high": round(float((m["pa_high"] - m["pa_high_sn"]).abs().median()), 4)}
    ca = pd.to_datetime(msgs["created_at"], utc=True)
    ny = ca.dt.tz_convert("America/New_York")
    fd = pd.to_datetime(msgs["file_date"])
    ny_naive = ny.dt.tz_localize(None)
    after_close = ny_naive >= fd + pd.Timedelta(hours=16)
    res["tweet_timing"] = {
        "tweets": int(len(msgs)), "with_timestamp": round(float(ca.notna().mean()), 4),
        "posted_after_NY_close_of_file_date": round(float(after_close.mean()), 4),
        "posted_before_file_date_NY": round(float((ny_naive < fd).mean()), 4),
        "posted_after_file_date_NY_midnight": round(float((ny_naive >= fd + pd.Timedelta(days=1)).mean()), 4)}

    # --- 2. samples, regime, composition ------------------------------------------------------------
    lab = s[s["labelled"]]
    el = lab[lab["eligible"]]
    res["samples"] = {sp: {"all_labelled": int((lab["split"] == sp).sum()), "eligible_labelled": int((el["split"] == sp).sum()),
                           "published_stocknet": PUBLISHED[sp]} for sp in PUBLISHED}
    res["T_distribution_eligible"] = el["T"].value_counts().sort_index().to_dict()
    reg = {}
    for sp in PUBLISHED:
        e = el[el["split"] == sp]
        a = s[s["split"] == sp]
        mkt = a.groupby("date")["ret"].mean()
        reg[sp] = {"up_share_eligible": round(float(e["label"].mean()), 4),
                   "mean_abs_ret": round(float(a["ret"].abs().mean()), 4),
                   "market_cum_return": round(float((1 + mkt).prod() - 1), 4),
                   "market_up_days": round(float((mkt > 0).mean()), 3),
                   "stocks": int(e["ticker"].nunique()),
                   "top5_stock_share": round(float(e["ticker"].value_counts(normalize=True).head(5).sum()), 3),
                   "top5_stocks": e["ticker"].value_counts().head(5).index.tolist()}
    res["regime"] = reg
    te = el[el["split"] == "test"]
    res["test_by_month"] = {str(k): {"n": int(len(g)), "up_share": round(float(g["label"].mean()), 3)}
                            for k, g in te.groupby(te["date"].dt.to_period("M"))}

    # --- 3. transparent predictability diagnostics (eligible labelled samples) ----------------------
    sessions = pd.DatetimeIndex(t["calendar"]["session"]).sort_values()
    jpos = pd.Series(np.arange(len(sessions)), index=sessions)
    px = panel.set_index(["ticker", "date"])[["pa_close", "pa_high", "pa_low"]]
    docs = msgs.groupby(["ticker", "slot"])["tokens"].apply(lambda r: " ".join(" ".join(t) for t in r))
    # after-close split of the documents of each slot (by timestamp)
    m2 = msgs.assign(ny=ny_naive, after=(ny_naive >= pd.to_datetime(msgs["slot"]) + pd.Timedelta(hours=16)))
    docs_before = m2[~m2["after"]].groupby(["ticker", "slot"])["tokens"].apply(lambda r: " ".join(" ".join(t) for t in r))

    def prev_session(d, k=1):
        return sessions[np.maximum(jpos[d].to_numpy() - k, 0)]

    def doc_of(frame, slot_dates, source=docs):
        keys = list(zip(frame["ticker"], slot_dates))
        return [source.get(k, "") for k in keys]

    def price_feats(frame, n=5):
        cols = []
        for k in range(1, n + 1):
            idx = list(zip(frame["ticker"], prev_session(frame["date"], k)))
            cols.append(px.reindex(idx).fillna(0.0).to_numpy())
        return np.hstack(cols)

    parts = {sp: el[el["split"] == sp] for sp in ["train", "validation", "test"]}
    y = {k: v["label"].astype(int).to_numpy() for k, v in parts.items()}
    diag = {"majority": {k: scores(y[k], np.full(len(y[k]), float(y["train"].mean()))) for k in ["validation", "test"]}}
    P = {k: price_feats(v) for k, v in parts.items()}
    mu, sd = P["train"].mean(0), P["train"].std(0) + 1e-9
    Pz = {k: (v - mu) / sd for k, v in P.items()}
    diag["logistic_price_5d"] = fit_eval(Pz["train"], y["train"], {k: Pz[k] for k in ["validation", "test"]}, y)

    def text_diag(name, slot_fn, source=docs, with_price=False):
        D = {k: doc_of(v, slot_fn(v), source) for k, v in parts.items()}
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True)
        Xtr = vec.fit_transform(D["train"])
        X = {k: vec.transform(D[k]) for k in ["validation", "test"]}
        if with_price:
            Xtr = sparse.hstack([Xtr, sparse.csr_matrix(Pz["train"])]).tocsr()
            X = {k: sparse.hstack([X[k], sparse.csr_matrix(Pz[k])]).tocsr() for k in X}
        diag[name] = fit_eval(Xtr, y["train"], X, y, C=0.5)

    # forecasting set-ups (information known before td, StockNet convention)
    text_diag("tfidf_tweets_last_day (slot td-1)", lambda v: prev_session(v["date"], 1))
    text_diag("tfidf_tweets_last_day_before_close (td-1, <16:00 NY)", lambda v: prev_session(v["date"], 1), docs_before)
    text_diag("tfidf_tweets_last_day + price", lambda v: prev_session(v["date"], 1), with_price=True)
    # look-ahead diagnostics (NOT forecasts)
    text_diag("LOOKAHEAD tfidf_tweets_same_day (slot td)", lambda v: v["date"])
    res["diagnostics"] = diag

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "eda.json").write_text(json.dumps(res, indent=1, default=str))
    lines = ["# StockNet (TEANet dataset 1): EDA before training", "",
             "Generated by `scripts/eda_stocknet.py` on the original release (github.com/yumoxu/stocknet-dataset).", "",
             "## Samples (labelled) against StockNet's published counts", "",
             "| split | all labelled | eligible (tweets every day) | published |", "|---|---|---|---|"]
    for sp, v in res["samples"].items():
        lines.append(f"| {sp} | {v['all_labelled']:,} | {v['eligible_labelled']:,} | {v['published_stocknet']:,} |")
    lines += ["", "## Regime by split (eligible samples)", "", "| split | up share | mean abs ret | market cum. return | stocks | top-5 share |",
              "|---|---|---|---|---|---|"]
    for sp, v in res["regime"].items():
        lines.append(f"| {sp} | {v['up_share_eligible']} | {v['mean_abs_ret']} | {v['market_cum_return']} | {v['stocks']} | {v['top5_stock_share']} {v['top5_stocks']} |")
    lines += ["", "## Transparent predictability diagnostics (fit on train, eligible labelled samples)", "",
              "| set-up | val acc | val MCC | test acc | test MCC | test AUC |", "|---|---|---|---|---|---|"]
    for k, v in diag.items():
        lines.append(f"| {k} | {v['validation']['acc']} | {v['validation']['mcc']} | {v['test']['acc']} | {v['test']['mcc']} | {v['test']['auc']} |")
    lines += ["", "Raw numbers (timing, features, months): `eda.json`."]
    (OUT / "eda.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps({k: res[k] for k in ["price_features", "tweet_timing", "T_distribution_eligible", "test_by_month"]}, default=str))


if __name__ == "__main__":
    main()
