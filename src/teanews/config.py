"""Project-wide constants: data locations, sample period and the paper's preprocessing choices.

Everything that a later stage (modelling, report) must agree on lives here, so that a change of
threshold or lag is made once. Values marked PAPER come from Zhang et al. (2022), Section 5.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

# --- Time ----------------------------------------------------------------------------------------
NY_TZ = "America/New_York"

# --- MT Newswires --------------------------------------------------------------------------------
# Clean Parquet delivery (stories + story_tickers), read with maqi_data. Pinned for reproducibility.
LIVE_DELIVERY = "20261120130713"
LIVE_FIRST_UTC = pd.Timestamp("2026-07-07 00:00", tz="UTC")  # first release in the clean delivery
# Raw North-America archive: one zip of daily zips of XML documents, 2016-01-01 -> 2026-07-10.
ARCHIVE_PATH = "maqi-newswires/archive/noam-archive.zip"
ARCHIVE_FIRST_DAY = "2016-01-01"
ARCHIVE_LAST_DAY = "2026-07-10"
# Known holes in the feed (UTC): no story at all between these instants. Stock-days whose news
# slot falls inside are "missing", not "no news" (found in the 2026-11-30 EDA).
NEWS_GAPS_UTC = [("2026-10-02 06:35", "2026-10-26 23:55")]
BODY_LEAD_CHARS = 600  # we keep only the lead of each body (enough for headline-level models)

# --- Prices (S&P Global Compustat, ohlcv-daily) --------------------------------------------------
PRICE_COLUMNS = ["gvkey", "iid", "ticker", "date", "open", "high", "low", "close", "volume",
                 "adj_factor", "currency", "shares_outstanding"]
MAX_GAP_DAYS = 5  # no return is computed across a gap longer than this (calendar days)

# --- Sample --------------------------------------------------------------------------------------
SAMPLE_START = "2016-01-01"
SAMPLE_END = "2026-11-20"  # last news timestamp in the clean delivery; prices stop at 2026-11-13

# --- Paper's preprocessing (PAPER) ---------------------------------------------------------------
UP_THRESHOLD = 0.0055     # movement >  0.55 %  -> label 1 (rise)
DOWN_THRESHOLD = -0.005   # movement <= -0.50 % -> label 0 (fall); in between: sample dropped
LAG_DAYS = 5              # trading days of history before the target day
MAX_MESSAGES = 30         # messages kept per stock-day
MAX_WORDS = 40            # words kept per message

# --- Universe ------------------------------------------------------------------------------------
UNIVERSE_SIZE = 100       # the paper's dataset 1 has 88 stocks; we keep the 100 most-covered
MIN_PRICE_COVERAGE = 0.95  # share of sample trading days with a valid return
EQUITY_TPCI = ("0", "F")  # Compustat issue type: 0 = common/ordinary share, F = ADR (no ETF '%', funds...)
FOCUSED_MAX_TICKERS = 3   # a story tagging more tickers is a market wrap / list, not stock-specific news


def cache_dir(sub: str = "") -> Path:
    """Where derived frames are cached: ``$TEANET_CACHE`` or ``~/.cache/teanet`` on the platform.

    We deliberately do NOT use ``maqi_data.cache.directory``: on the platform it resolves to a
    folder shared between users (/home/users/.shared/cache/maqi/...). Our cache is private.
    It holds licensed records: it must stay inside the working environment (MaQI platform or a
    Colab session) and is never committed, copied to a laptop or uploaded anywhere.
    Purge it with ``python scripts/build_data.py --purge``."""
    root = Path(os.environ.get("TEANET_CACHE", Path.home() / ".cache" / "teanet"))
    p = root / sub if sub else root
    p.mkdir(parents=True, exist_ok=True)
    return p
