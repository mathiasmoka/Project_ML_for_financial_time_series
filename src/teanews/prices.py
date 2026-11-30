"""Daily prices from the S&P Global Compustat mirror (``maqi_data.read("ohlcv-daily")``).

Columns used: gvkey, iid, ticker, date, open, high, low, close, volume, adj_factor (AJEXDI),
currency, shares_outstanding. ``ticker`` is the CURRENT ticker of the security, so a company that
changed symbol (FB -> META in 2022) has its whole history under the new symbol.

Returns are split-adjusted price returns (close / adj_factor); dividends are NOT included. The
paper uses dividend- and split-adjusted closes (Yahoo "Adj Close"); on a one-day horizon the
difference only matters on ex-dividend days (a small negative bias of the order of the yield/4).
"""
from __future__ import annotations

import time
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from . import config as C


def load_prices(tickers: Iterable[str], start: str = C.SAMPLE_START, end: str = C.SAMPLE_END,
                cache_name: str | None = None, refresh: bool = False, log: Callable = print) -> pd.DataFrame:
    """Read OHLCV for ``tickers`` (current tickers) and add returns and the paper's price features."""
    path = C.cache_dir("prices") / f"{cache_name}.parquet" if cache_name else None
    if path is not None and path.exists() and not refresh:
        return pd.read_parquet(path)
    import maqi_data as maqi
    import polars as pl
    t0 = time.time()
    tickers = sorted(set(tickers))
    # maqi.read("ohlcv-daily", tickers=[...]) is very slow for hundreds of tickers (> 10 min for
    # 400); one lazy Polars scan with an is_in filter reads the same rows in about a minute.
    lf = maqi.spglobal.scan("ohlcv-daily", start=start, end=end, limit=None)
    px = (lf.filter(pl.col("ticker").is_in(tickers)).select(C.PRICE_COLUMNS).collect().to_pandas())
    px = px[px["currency"] == "USD"].copy()
    px["date"] = pd.to_datetime(px["date"])
    # one security per ticker: the (gvkey, iid) with the longest history
    px["key"] = px["gvkey"].astype(str) + ":" + px["iid"].astype(str)
    best = (px.groupby(["ticker", "key"]).size().rename("n").reset_index()
            .sort_values("n").drop_duplicates("ticker", keep="last"))
    px = px.merge(best[["ticker", "key"]], on=["ticker", "key"])
    px = add_returns(px)
    log(f"  prices: {len(tickers)} tickers requested, {px['ticker'].nunique()} found, "
        f"{len(px):,} rows, {px['date'].min().date()} -> {px['date'].max().date()}, {time.time() - t0:.0f}s")
    if path is not None:
        px.to_parquet(path, index=False)
    return px


def add_returns(px: pd.DataFrame) -> pd.DataFrame:
    """Adjusted prices, close-to-close return and the paper's normalised price vector (eq. 10-11):
    p_a = [close_t, high_t, low_t] / close_{t-1} - 1, all split-adjusted."""
    px = px.sort_values(["ticker", "date"]).reset_index(drop=True)
    adj = px["adj_factor"].where(px["adj_factor"] > 0).fillna(1.0)
    for c in ("open", "high", "low", "close"):
        px[f"adj_{c}"] = px[c] / adj
    g = px.groupby("ticker", sort=False)
    prev = g["adj_close"].shift(1)
    gap = g["date"].diff().dt.days
    valid = (gap <= C.MAX_GAP_DAYS) & (prev > 0)
    px["ret"] = (px["adj_close"] / prev - 1).where(valid)
    px.loc[px["ret"].abs() > 1.0, "ret"] = np.nan  # |r| > 100 %: data error or mis-adjusted split
    px["pa_close"] = px["ret"]
    px["pa_high"] = (px["adj_high"] / prev - 1).where(px["ret"].notna())
    px["pa_low"] = (px["adj_low"] / prev - 1).where(px["ret"].notna())
    px["log_ret"] = np.log1p(px["ret"])
    px["mcap"] = px["close"] * px["shares_outstanding"].where(px["shares_outstanding"] > 0)
    px["dollar_volume"] = px["close"] * px["volume"]
    return px


def movement_label(ret: pd.Series, up: float = C.UP_THRESHOLD, down: float = C.DOWN_THRESHOLD) -> pd.Series:
    """Paper's binary target: 1 if ret > up, 0 if ret <= down, NaN (sample dropped) in between."""
    lab = pd.Series(np.nan, index=ret.index, dtype="float64")
    lab[ret > up] = 1.0
    lab[ret <= down] = 0.0
    return lab


def price_coverage(px: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.Series:
    """Share of sample sessions with a valid return, per ticker."""
    ok = px[px["ret"].notna() & px["date"].isin(sessions)]
    return (ok.groupby("ticker")["date"].nunique() / len(sessions)).rename("price_coverage")
