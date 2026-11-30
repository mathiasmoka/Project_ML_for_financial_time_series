"""Point-in-time alignment of news with trading sessions.

Convention (stricter than the paper, which groups tweets by calendar day):

* every story gets a **slot**: the first NYSE session whose close is strictly after its release
  time. A story released at 15:59 NY on day d belongs to slot d; at 16:00 or later, or on a
  weekend/holiday, to the next session.
* the information set available when the day-``td`` movement (close td-1 -> close td) is predicted,
  i.e. at the close of td-1, is every story with slot <= td-1. The paper's lag window of 5 days is
  therefore the 5 slots td-5 .. td-1.
* stories in slot td itself are *contemporaneous* with the td movement: used in the EDA to measure
  the price reaction to news, never as a predictor.

The session calendar is read from the price data (days on which most of the universe trades), so
no extra dependency is needed; close times are 16:00 New York except the NYSE 13:00 early closes
(day after Thanksgiving, 24 December and 3 July when they are sessions).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def _is_early_close(d: pd.Timestamp) -> bool:
    if (d.month, d.day) in {(7, 3), (12, 24)}:
        return True
    if d.month == 11 and d.weekday() == 4:  # Friday after the 4th Thursday of November
        thursdays = pd.date_range(f"{d.year}-11-01", f"{d.year}-11-30", freq="W-THU")
        return d == thursdays[3] + pd.Timedelta(days=1)
    return False


def session_calendar(px: pd.DataFrame, min_share: float = 0.8) -> pd.DataFrame:
    """Sessions = dates on which at least ``min_share`` of the tickers in ``px`` have a price."""
    n = px["ticker"].nunique()
    counts = px.groupby("date")["ticker"].nunique()
    days = pd.DatetimeIndex(sorted(counts[counts >= min_share * n].index))
    close_local = [d + pd.Timedelta(hours=13 if _is_early_close(d) else 16) for d in days]
    open_local = [d + pd.Timedelta(hours=9, minutes=30) for d in days]
    cal = pd.DataFrame({"session": days})
    cal["open_utc"] = pd.DatetimeIndex(open_local).tz_localize(C.NY_TZ).tz_convert("UTC")
    cal["close_utc"] = pd.DatetimeIndex(close_local).tz_localize(C.NY_TZ).tz_convert("UTC")
    cal["early_close"] = [_is_early_close(d) for d in days]
    return cal


def assign_slot(release_utc: pd.Series, cal: pd.DataFrame) -> pd.Series:
    """First session whose close is strictly after the release (NaT after the last session)."""
    closes = cal["close_utc"].to_numpy()
    rel = pd.to_datetime(release_utc, utc=True).to_numpy()
    idx = np.searchsorted(closes, rel, side="right")
    sess = cal["session"].to_numpy()
    out = np.full(len(rel), np.datetime64("NaT"), dtype="datetime64[ns]")
    ok = idx < len(sess)
    out[ok] = sess[idx[ok]]
    return pd.Series(pd.DatetimeIndex(out), index=release_utc.index, name="slot")


def release_phase(release_utc: pd.Series, cal: pd.DataFrame) -> pd.Series:
    """'regular' (open <= t < close of a session), 'pre-open' (same NY day, before the open),
    'after-close' (same NY day, after the close) or 'non-trading day'."""
    rel = pd.to_datetime(release_utc, utc=True)
    ny_day = rel.dt.tz_convert(C.NY_TZ).dt.tz_localize(None).dt.normalize()
    c = cal.set_index("session")
    o = ny_day.map(c["open_utc"])
    cl = ny_day.map(c["close_utc"])
    phase = pd.Series("non-trading day", index=rel.index)
    phase[o.notna() & (rel < o)] = "pre-open"
    phase[o.notna() & (rel >= o) & (rel < cl)] = "regular"
    phase[cl.notna() & (rel >= cl)] = "after-close"
    return phase


def lag_sessions(cal: pd.DataFrame, lag: int = C.LAG_DAYS) -> pd.DataFrame:
    """For every session td: the ``lag`` previous sessions td-lag .. td-1 (paper's lag window)."""
    s = cal["session"].reset_index(drop=True)
    out = pd.DataFrame({"session": s})
    for k in range(1, lag + 1):
        out[f"lag{k}"] = s.shift(k)
    return out
