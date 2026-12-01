"""The ORIGINAL StockNet dataset (Xu & Cohen, ACL 2018) = the TEANet paper's dataset 1, with an
exact port of StockNet's sample construction (github.com/yumoxu/stocknet-code, src/DataPipe.py),
which TEANet follows ("objective-level temporal auxiliary", 5 calendar days, 30 msgs x 40 words).

Archive: https://github.com/yumoxu/stocknet-dataset (MIT), downloaded once (SHA-256 pinned).
    price/raw/<T>.csv             Yahoo: Date, Open, High, Low, Close, Adj Close, Volume
    price/preprocessed/<T>.txt    date, movement %, open/high/low relative to the previous ADJUSTED
                                  close (but from RAW open/high/low), close change in DOLLARS, volume
    tweet/preprocessed/<T>/<date> JSON lines {"text": [tokens], "created_at": UTC, "user_id_str"}

StockNet's DataPipe, reproduced here (checked line by line on 2026-12-01):
* target day td: every trading day of the phase; dropped if -0.5 % <= movement < +0.55 %;
* sequence = trading days in [td-4, td] (calendar days), T = 2..5; position t predicts the
  movement of ts[t] from the price features of the PREVIOUS trading day;
* tweets: files dated td-5 .. td-1; a file dated d goes to the first position with d < ts[t];
  at most 30 messages per position (earliest files first, file order), 40 words per message;
* sample kept only if EVERY position has at least one message (max_threshold = 0);
* auxiliary labels = sign of the movement (no dead band); target label = thresholded movement;
* the stock-symbol position in each tweet (``ss_index``) is located (StockNet get_ss_index).

Price features (``feature_set``):
* ``stocknet`` - what StockNet's DataPipe feeds: preprocessed columns [high, low, close-change $];
* ``paper``    - TEANet eq. (10-11) computed consistently: [close, high, low]_t / close_{t-1} - 1,
                 with the adjusted close return and the raw intraday ratios.
"""
from __future__ import annotations

import hashlib
import io
import json
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from .. import config as C

ARCHIVE_URL = "https://codeload.github.com/yumoxu/stocknet-dataset/zip/refs/heads/master"
ARCHIVE_SHA256 = "0d8437981847d19ef7714cf1b26d40b8e708e1b228a9f8c33d2a54b9db379d05"
PREFIX = "stocknet-dataset-master/"
# StockNet config.yml (train [2014-01-01, 2015-08-01), dev [2015-08-01, 2015-10-01), test [2015-10-01, 2016-01-01))
SPLITS = {"train": ("2014-01-01", "2015-07-31"), "validation": ("2015-08-01", "2015-09-30"),
          "test": ("2015-10-01", "2015-12-31")}
MAX_N_DAYS, MAX_N_MSGS, MAX_N_WORDS = 5, 30, 40
UP, DOWN = 0.0055, -0.005  # StockNet: drop if DOWN <= mv < UP


def fetch_archive(log=print):
    path = C.cache_dir("external") / "stocknet-dataset.zip"
    if not path.exists():
        log(f"  downloading {ARCHIVE_URL} (~94 MB, once)")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(ARCHIVE_URL, tmp)
        tmp.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != ARCHIVE_SHA256:
        raise ValueError(f"unexpected checksum for {path}: {digest}")
    return path


def load_prices(log=print) -> pd.DataFrame:
    """Raw Yahoo prices merged with StockNet's preprocessed file, per ticker and date."""
    out = []
    with zipfile.ZipFile(fetch_archive(log)) as z:
        for n in z.namelist():
            if n.startswith(PREFIX + "price/preprocessed/") and n.endswith(".txt"):
                tk = n.split("/")[-1][:-4]
                pre = pd.read_csv(io.BytesIO(z.read(n)), sep="\t", header=None,
                                  names=["date", "mv", "sn_open", "sn_high", "sn_low", "sn_close_diff", "sn_volume"])
                raw_name = PREFIX + f"price/raw/{tk}.csv"
                raw = pd.read_csv(io.BytesIO(z.read(raw_name))) if raw_name in z.namelist() else None
                pre["date"] = pd.to_datetime(pre["date"])
                if raw is not None:
                    raw = raw.rename(columns={"Date": "date", "Open": "open", "High": "high", "Low": "low",
                                              "Close": "close", "Adj Close": "adj_close", "Volume": "volume"})
                    raw["date"] = pd.to_datetime(raw["date"])
                    pre = pre.merge(raw, on="date", how="left")
                pre["ticker"] = tk
                out.append(pre)
    px = pd.concat(out, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    g = px.groupby("ticker", sort=False)
    prev_close = g["close"].shift(1)
    # TEANet eq. (10-11), consistent units: adjusted close return; intraday high/low ratios from raw prices
    px["paper_close"] = px["mv"]
    px["paper_high"] = (px["high"] / px["close"]) * (1 + px["mv"]) - 1
    px["paper_low"] = (px["low"] / px["close"]) * (1 + px["mv"]) - 1
    px["raw_close_ret"] = px["close"] / prev_close - 1
    adj = (px["adj_close"] / px["close"]).where(px["close"] > 0)
    px["o"], px["h"], px["l"], px["c"] = px["open"] * adj, px["high"] * adj, px["low"] * adj, px["adj_close"]
    return px


def load_tweets(log=print) -> pd.DataFrame:
    """Preprocessed tweets: ticker, file date, position in file, tokens, created_at (UTC)."""
    rows = []
    with zipfile.ZipFile(fetch_archive(log)) as z:
        for n in z.namelist():
            parts = n.split("/")
            if len(parts) != 5 or parts[1] != "tweet" or parts[2] != "preprocessed" or not parts[4]:
                continue
            tk, d = parts[3], parts[4]
            for k, line in enumerate(z.read(n).decode("utf-8", "ignore").splitlines()):
                try:
                    m = json.loads(line)
                except ValueError:
                    continue
                toks = m.get("text") or []
                if toks:
                    rows.append((tk, d, k, toks, m.get("created_at")))
    tw = pd.DataFrame(rows, columns=["ticker", "file_date", "pos", "tokens", "created_at"])
    tw["file_date"] = pd.to_datetime(tw["file_date"])
    tw["created_at"] = pd.to_datetime(tw["created_at"], format="%a %b %d %H:%M:%S %z %Y", errors="coerce", utc=True)
    return tw


def ss_index(words: list[str], ss: str) -> int:
    """StockNet DataPipe.get_ss_index: position of the stock symbol in a tokenised tweet."""
    ss = ss.lower()
    idx = len(words) - 1
    if ss in words:
        return words.index(ss)
    if "$" in words:
        d = words.index("$")
        if d != len(words) - 1 and ss in words[d + 1]:
            return d + 1
        for i in range(d + 1, len(words)):
            if ss in words[i]:
                return i
    return idx


def build(feature_set: str = "paper", log=print) -> dict[str, pd.DataFrame]:
    """Tables in the teanews schema + the StockNet sample index (column ``T`` = sequence length)."""
    t0 = time.time()
    px = load_prices(log)
    lo, hi = pd.Timestamp("2013-12-15"), pd.Timestamp("2016-01-01")
    px = px[(px["date"] >= lo) & (px["date"] < hi)]
    tickers = sorted(px["ticker"].unique())
    sessions = pd.DatetimeIndex(sorted(px["date"].unique()))
    cal = pd.DataFrame({"session": sessions})
    fs = {"paper": ["paper_close", "paper_high", "paper_low"],
          "stocknet": ["sn_close_diff", "sn_high", "sn_low"]}[feature_set]
    panel = pd.MultiIndex.from_product([tickers, sessions], names=["ticker", "date"]).to_frame(index=False)
    p = px[["ticker", "date", "mv", *fs]].rename(columns=dict(zip(fs, ["pa_close", "pa_high", "pa_low"])))
    panel = panel.merge(p, on=["ticker", "date"], how="left").rename(columns={"mv": "ret"})
    lab = pd.Series(np.nan, index=panel.index)
    lab[panel["ret"] >= UP] = 1.0
    lab[panel["ret"] < DOWN] = 0.0
    panel["label"] = lab

    tw = load_tweets(log)
    tw = tw[tw["ticker"].isin(tickers) & (tw["file_date"] >= lo - pd.Timedelta(days=7)) & (tw["file_date"] < hi)]
    # a file dated d informs the first trading day strictly after d  <=>  slot = last session <= d
    s = sessions.to_numpy()
    idx = np.searchsorted(s, tw["file_date"].to_numpy(dtype="datetime64[ns]"), side="right") - 1
    ok = idx >= 0
    tw = tw[ok].copy()
    tw["slot"] = s[idx[ok]]
    tw["tokens"] = tw["tokens"].map(lambda t: list(t)[:MAX_N_WORDS])
    tw["ss_index"] = [ss_index(t, tk) for t, tk in zip(tw["tokens"], tw["ticker"])]
    messages = pd.DataFrame({
        "ticker": tw["ticker"].to_numpy(), "transmission_id": np.arange(len(tw)),
        # ordering key reproducing StockNet: earliest file first, then file order
        "release_time": tw["file_date"].to_numpy() + pd.to_timedelta(tw["pos"].to_numpy(), unit="s"),
        "created_at": tw["created_at"].to_numpy(), "file_date": tw["file_date"].to_numpy(),
        "slot": tw["slot"].to_numpy(), "n_tickers": 1, "tokens": tw["tokens"].to_numpy(),
        "ss_index": tw["ss_index"].to_numpy(), "headline": "", "body_lead": ""})

    n = messages.groupby(["ticker", "slot"]).size().rename("n_news").reset_index().rename(columns={"slot": "date"})
    panel = panel.merge(n, on=["ticker", "date"], how="left")
    panel["n_news"] = panel["n_news"].fillna(0).astype("int32")
    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    panel["news_missing"] = False
    panel["gap_in_lag"] = False
    samples = stocknet_samples(panel)
    ohlc = px[["ticker", "date", "o", "h", "l", "c"]].reset_index(drop=True)
    stats = pd.DataFrame([{"dataset": "stocknet", "feature_set": feature_set, "stocks": len(tickers),
                           "sessions": len(sessions), "tweets": int(len(messages)),
                           "build_seconds": round(time.time() - t0, 1)}])
    log(f"  stocknet ({feature_set}): {len(tickers)} stocks, {len(sessions)} sessions, {len(messages):,} tweets")
    return {"calendar": cal, "messages": messages, "panel": panel, "ohlc": ohlc, "samples": samples, "stats": stats}


def stocknet_samples(panel: pd.DataFrame, require_all_days_text: bool = True) -> pd.DataFrame:
    """StockNet sample index: one row per (ticker, td) with T = #trading days in [td-4, td].

    Position k = 0..T-1 is session j-T+1+k (j = td); it reads the news slot and price features of
    the previous session. Columns: ticker, date, split, T, ret, label, labelled, eligible (every
    position has >= 1 message and prices), n_news_lag (messages over the T info slots), has_text."""
    rows = []
    for tk, g in panel.groupby("ticker", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        dates = g["date"].to_numpy()
        price_ok = g[["pa_close", "pa_high", "pa_low"]].notna().all(axis=1).to_numpy()
        nn = g["n_news"].to_numpy()
        ret = g["ret"].to_numpy()
        lab = g["label"].to_numpy()
        for j in range(1, len(g)):
            td = dates[j]
            lo = td - np.timedelta64(MAX_N_DAYS - 1, "D")
            i0 = j
            while i0 - 1 >= 0 and dates[i0 - 1] >= lo:
                i0 -= 1
            T = j - i0 + 1
            if i0 - 1 < 0 or np.isnan(ret[j]):
                continue
            info = np.arange(i0 - 1, j)                      # previous session of each position
            prices_ok = bool(price_ok[info].all())
            counts = nn[info]
            rows.append((tk, td, T, ret[j], lab[j], prices_ok, bool((counts > 0).all()), int(counts.sum())))
    s = pd.DataFrame(rows, columns=["ticker", "date", "T", "ret", "label", "prices_ok", "all_days_text", "n_news_lag"])
    s["date"] = pd.to_datetime(s["date"])
    s["split"] = pd.Series(pd.NA, index=s.index, dtype="object")
    for name, (a, b) in SPLITS.items():
        s.loc[(s["date"] >= a) & (s["date"] <= b), "split"] = name
    s = s[s["split"].notna() & s["prices_ok"]]
    s["eligible"] = s["all_days_text"] if require_all_days_text else True
    s["labelled"] = s["label"].notna()
    s["has_text"] = s["n_news_lag"] > 0
    return s.drop(columns=["prices_ok"]).reset_index(drop=True)
