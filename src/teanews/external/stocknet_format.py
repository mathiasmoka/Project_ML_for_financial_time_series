"""Public tweet + price benchmarks in the StockNet / SLOT format (no MaQI licence involved).

Source: ``data.zip`` of https://github.com/deeptrade-public/slot (Soun et al., IEEE BigData 2022),
which ships three datasets with the same layout:
    <name>/price/<TICKER>.csv   date, c_open, c_high, c_low, n_close, n_adj_close, adj_sum_5..30,
                                label, closing_price_for_label
    <name>/tweet/<TICKER>/<YYYY-MM-DD>   JSON lines {"text": ...}, one file per stock and calendar day
* ``bigdata22``: 50 stocks, 2019-07-05 -> 2020-06-30 (Soun et al. 2022)
* ``acl18``    : 87 stocks, 2014-2015 = StockNet (Xu & Cohen 2018) = the TEANet paper's dataset 1
* ``cikm18``   : 38 stocks, 2017 (Wu et al. 2018) - registered but not used yet

Facts checked on the files (2026-12-01):
* ``label[d]`` is the movement of day d (close d-1 -> close d), +1 if >= +0.55 %, -1 if <= -0.50 %,
  0 in the dead band: identical to the TEANet thresholds (100 % match when recomputed);
* ``n_adj_close[d] = 100 * (P_d / P_{d-1} - 1)`` with P = ``closing_price_for_label`` (adjusted close);
* ``c_open/c_high/c_low = 100 * (open/high/low_d / close_d - 1)``;
* tweets carry **no timestamp**, only the calendar day of the file.

This module converts a dataset into the same tables as the MT Newswires pipeline (calendar,
messages, panel), so that ``splits``, ``teanet.data``, the models and ``evaluation`` are reused as is.
"""
from __future__ import annotations

import hashlib
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config as C, prices

ARCHIVE_URL = "https://github.com/deeptrade-public/slot/raw/main/data.zip"
ARCHIVE_SHA256 = "f286d59b3774357ac320bc19bc4bb1126a8d192ebaea6b9adb788d85412d44e8"

# Splits: ACL18 = StockNet / TEANet Table 1 (dataset 1). BigData22: the SLOT paper splits
# chronologically without publishing dates; ours = 9 / 1 / 2 months of its 12-month period.
DATASETS: dict[str, dict] = {
    "bigdata22": {"period": ("2019-07-05", "2020-06-30"),
                  "splits": {"train": ("2019-07-05", "2020-03-31"), "validation": ("2020-04-01", "2020-04-30"),
                             "test": ("2020-05-01", "2020-06-30")},
                  "reference": "Soun et al. (2022), IEEE BigData"},
    "acl18": {"period": ("2014-01-01", "2015-12-31"),
              "splits": {"train": ("2014-01-01", "2015-07-31"), "validation": ("2015-08-01", "2015-09-30"),
                         "test": ("2015-10-01", "2015-12-31")},
              "reference": "Xu & Cohen (2018), StockNet; TEANet dataset 1"},
    "cikm18": {"period": ("2017-01-03", "2017-12-28"),
               "splits": {"train": ("2017-01-03", "2017-08-31"), "validation": ("2017-09-01", "2017-10-31"),
                          "test": ("2017-11-01", "2017-12-28")},
               "reference": "Wu et al. (2018), CH-RNN"},
}

TWEET_RULES = {
    # literature convention (StockNet, TEANet, SLOT): a tweet dated d informs every target day > d,
    # i.e. it is assigned to the last session <= d. Mild look-ahead: tweets posted after the close of
    # td-1 are used to predict the close-to-close move of td.
    "calendar": "last session <= tweet date",
    # conservative: every tweet is treated as posted after the close of its day.
    "strict": "first session > tweet date",
}


def fetch_archive(log=print) -> Path:
    """Download data.zip once into ~/.cache/teanet/external and check its SHA-256."""
    path = C.cache_dir("external") / "slot_data.zip"
    if not path.exists():
        log(f"  downloading {ARCHIVE_URL} (~71 MB, once)")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(ARCHIVE_URL, tmp)
        tmp.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != ARCHIVE_SHA256:
        raise ValueError(f"unexpected checksum for {path}: {digest}")
    return path


def load_prices(name: str, log=print) -> pd.DataFrame:
    """One row per (ticker, date) with the paper's price features, label and adjusted OHLC."""
    rows = []
    with zipfile.ZipFile(fetch_archive(log)) as z:
        for member in z.namelist():
            if member.startswith(f"{name}/price/") and member.endswith(".csv"):
                df = pd.read_csv(io.BytesIO(z.read(member)))
                df["ticker"] = Path(member).stem
                rows.append(df)
    px = pd.concat(rows, ignore_index=True)
    px["date"] = pd.to_datetime(px["date"])
    px = px.sort_values(["ticker", "date"]).reset_index(drop=True)
    P = px["closing_price_for_label"].astype(float)
    px["ret"] = px["n_adj_close"] / 100.0
    # paper eq. (10-11): [close, high, low]_t / close_{t-1} - 1 ; high/close is adjustment-invariant
    px["pa_close"] = px["ret"]
    px["pa_high"] = (1 + px["c_high"] / 100.0) * (1 + px["ret"]) - 1
    px["pa_low"] = (1 + px["c_low"] / 100.0) * (1 + px["ret"]) - 1
    px["label_file_raw"] = px["label"].astype(float)          # the file's own 1 / -1 / 0
    px["label"] = prices.movement_label(px["ret"])            # ours: 1 / 0 / NaN (same thresholds)
    px["file_label"] = px["label"].map({1.0: 1.0, 0.0: -1.0}).fillna(0.0)
    px["c"] = P
    px["o"] = P * (1 + px["c_open"] / 100.0)
    px["h"] = P * (1 + px["c_high"] / 100.0)
    px["l"] = P * (1 + px["c_low"] / 100.0)
    return px


def _texts(raw: bytes) -> list[str]:
    out = []
    for line in raw.decode("utf-8", "ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            t = json.loads(line).get("text", "")
        except (ValueError, AttributeError):
            continue
        out.append(" ".join(t) if isinstance(t, list) else str(t))
    return out


def load_tweets(name: str, start: str, end: str, log=print) -> pd.DataFrame:
    """One row per tweet: ticker, calendar date (file name), text, position in the file."""
    rows = []
    a, b = pd.Timestamp(start) - pd.Timedelta(days=15), pd.Timestamp(end)
    with zipfile.ZipFile(fetch_archive(log)) as z:
        for member in z.namelist():
            parts = member.split("/")
            if len(parts) != 4 or parts[0] != name or parts[1] != "tweet" or not parts[3]:
                continue
            try:
                d = pd.Timestamp(parts[3])
            except ValueError:
                continue
            if not (a <= d <= b):
                continue
            for k, t in enumerate(_texts(z.read(member))):
                rows.append((parts[2], d, k, t))
    return pd.DataFrame(rows, columns=["ticker", "date", "pos", "text"])


def build(name: str, tweet_rule: str = "calendar", log=print) -> dict[str, pd.DataFrame]:
    """calendar / messages / panel tables in the schema of teanews.dataset (MT Newswires)."""
    if tweet_rule not in TWEET_RULES:
        raise ValueError(f"tweet_rule must be one of {list(TWEET_RULES)}")
    t0 = time.time()
    spec = DATASETS[name]
    start, end = spec["period"]
    px = load_prices(name, log)
    px = px[(px["date"] >= pd.Timestamp(start) - pd.Timedelta(days=15)) & (px["date"] <= end)]
    tickers = sorted(px["ticker"].unique())
    counts = px.groupby("date")["ticker"].nunique()
    sessions = pd.DatetimeIndex(sorted(counts[counts >= 0.8 * len(tickers)].index))
    cal = pd.DataFrame({"session": sessions})

    tw = load_tweets(name, start, end, log)
    tw = tw[tw["ticker"].isin(tickers)]
    d = tw["date"].to_numpy(dtype="datetime64[ns]")
    s = sessions.to_numpy()
    if tweet_rule == "calendar":
        idx = np.searchsorted(s, d, side="right") - 1
    else:
        idx = np.searchsorted(s, d, side="right")
    ok = (idx >= 0) & (idx < len(s))
    tw = tw[ok].copy()
    tw["slot"] = s[idx[ok]]
    # messages in the MT Newswires schema; within a day, file order stands in for time
    messages = pd.DataFrame({
        "ticker": tw["ticker"].to_numpy(), "transmission_id": np.arange(len(tw)),
        "release_time": tw["date"].to_numpy() + pd.to_timedelta(tw["pos"].to_numpy(), unit="s"),
        "slot": tw["slot"].to_numpy(), "n_tickers": 1, "headline": tw["text"].to_numpy(), "body_lead": ""})

    grid = pd.MultiIndex.from_product([tickers, sessions], names=["ticker", "date"]).to_frame(index=False)
    panel = grid.merge(px[["ticker", "date", "ret", "pa_close", "pa_high", "pa_low", "label"]],
                       on=["ticker", "date"], how="left")
    n = messages.groupby(["ticker", "slot"]).size().rename("n_news").reset_index().rename(columns={"slot": "date"})
    panel = panel.merge(n, on=["ticker", "date"], how="left")
    panel["n_news"] = panel["n_news"].fillna(0).astype("int32")
    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = panel.groupby("ticker", sort=False)
    panel["n_news_lag"] = g["n_news"].transform(lambda x: x.shift(1).rolling(C.LAG_DAYS, min_periods=1).sum()).fillna(0)
    panel["news_missing"] = False
    panel["gap_in_lag"] = False
    ohlc = px[["ticker", "date", "o", "h", "l", "c"]].reset_index(drop=True)
    stats = {"dataset": name, "tweet_rule": tweet_rule, "stocks": len(tickers), "sessions": len(sessions),
             "first_session": str(sessions.min().date()), "last_session": str(sessions.max().date()),
             "tweets": int(len(messages)), "label_check_vs_file": float(
                 (px["file_label"] == px["label_file_raw"]).mean()) if "label_file_raw" in px else None,
             "build_seconds": round(time.time() - t0, 1)}
    log(f"  {name} ({tweet_rule}): {len(tickers)} stocks, {len(sessions)} sessions, {len(messages):,} tweets")
    return {"calendar": cal, "messages": messages, "panel": panel, "ohlc": ohlc, "stats": pd.DataFrame([stats])}
