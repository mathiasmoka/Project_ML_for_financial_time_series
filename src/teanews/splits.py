"""Chronological train / validation / test split and the sample index shared by every model.

A *sample* is a (ticker, target day td) pair. Its inputs are the 5 lag slots td-5 .. td-1 (news and
price features known at the close of td-1, see align.py); its target is the movement of td.

Two populations are kept, with a flag:
* ``labelled``  : |return| outside the paper's dead band (> +0.55 % or <= -0.50 %). Models are
                  trained and scored (accuracy, MCC) on these, exactly as in the paper;
* all samples   : every stock-day with valid inputs, labelled or not. The trading simulation must
                  use them: whether a move will leave the dead band is not known at prediction time.

The split is by target date (no shuffling across time), as in the paper. No embargo is needed:
targets are one day ahead, and the inputs of an early validation/test sample (lag window in the
previous split) are past information, not leaked labels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

# Default split = MT Newswires dataset. External datasets pass their own (external/stocknet_format.py).
SPLITS: dict[str, tuple[str, str]] = {
    "train": ("2016-01-01", "2022-12-31"),
    "validation": ("2023-01-01", "2023-12-31"),
    "test": ("2024-01-01", "2026-11-20"),
}


def assign_split(dates: pd.Series, splits: dict | None = None) -> pd.Series:
    out = pd.Series(pd.NA, index=dates.index, dtype="object")
    for name, (a, b) in (splits or SPLITS).items():
        out[(dates >= a) & (dates <= b)] = name
    return out


def sample_index(panel: pd.DataFrame, lag: int = C.LAG_DAYS, splits: dict | None = None) -> pd.DataFrame:
    """One row per (ticker, td) with valid model inputs.

    Valid = the lag slots td-lag .. td-1 all have price features (pa_close, pa_high, pa_low), the
    target day has a return, and no lag slot falls in a known news-feed hole (``gap_in_lag``).
    Columns: ticker, date, split, t_idx (session position in the ticker's grid), ret, label,
    labelled, n_news_lag, has_text."""
    p = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    p["t_idx"] = p.groupby("ticker").cumcount()
    price_ok = p[["pa_close", "pa_high", "pa_low"]].notna().all(axis=1).astype(int)
    # all lag slots t-lag .. t-1 have prices  <=>  rolling min over the previous `lag` rows == 1
    lag_ok = price_ok.groupby(p["ticker"]).transform(lambda x: x.shift(1).rolling(lag, min_periods=lag).min())
    valid = (lag_ok == 1) & p["ret"].notna() & ~p["gap_in_lag"] & (p["t_idx"] >= lag)
    s = p.loc[valid, ["ticker", "date", "t_idx", "ret", "label", "n_news_lag"]].copy()
    s["split"] = assign_split(s["date"], splits)
    s = s[s["split"].notna()]
    s["labelled"] = s["label"].notna()
    s["has_text"] = s["n_news_lag"] > 0
    return s.reset_index(drop=True)


def split_summary(samples: pd.DataFrame, splits: dict | None = None) -> pd.DataFrame:
    rows = []
    for name, (a, b) in (splits or SPLITS).items():
        s = samples[samples["split"] == name]
        lab = s[s["labelled"]]
        rows.append({
            "split": name, "from": a, "to": str(s["date"].max().date()) if len(s) else b,
            "sessions": int(s["date"].nunique()), "stocks": int(s["ticker"].nunique()),
            "samples_all": int(len(s)), "samples_labelled": int(len(lab)),
            "labelled_share": float(len(lab) / max(len(s), 1)),
            "up_share_labelled": float(lab["label"].mean()) if len(lab) else np.nan,
            "with_text_labelled": float(lab["has_text"].mean()) if len(lab) else np.nan,
        })
    return pd.DataFrame(rows)
