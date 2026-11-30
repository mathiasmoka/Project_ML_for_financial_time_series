"""Light, transparent text features for the EDA (no model): headline categories and a small
finance lexicon score. They describe the corpus; the TEANet text encoder will learn its own.

Category patterns are adapted from docs/news-data-access/mtn_research/mtn/parse.py.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

CATEGORIES = {
    "analyst_up": r"price (?:objective|target) (?:up|raised|boosted|lifted|increased|hiked)|raises? (?:the )?(?:price )?(?:objective|target)|\bupgrade[sd]?\b|\bto (?:buy|outperform|overweight) from\b",
    "analyst_down": r"price (?:objective|target) (?:down|cut|lowered|slashed|reduced|trimmed)|(?:cuts?|lowers?|trims?|slashes?) (?:the )?(?:price )?(?:objective|target)|\bdowngrade[sd]?\b|\bto (?:sell|underperform|underweight|neutral|hold) from\b",
    "earnings": r"\b(?:earnings|eps|q[1-4]\b|quarterly (?:results|profit|loss|revenue)|revenue|profit|guidance|outlook)\b",
    "m_and_a": r"\b(?:to acquire|acquisition|acquires|merger|takeover|buyout|to be acquired|deal to buy)\b",
    "market_wrap": r"\b(?:stocks?|equities|wall street|s&p 500|nasdaq|dow)\b.*\b(?:close|open|rally|slip|rise|fall|mixed)\b|\bsector update\b|\bmarket chatter\b",
    "insider_or_filing": r"\b(?:insider|sec filing|form 4|13f|stake)\b",
}
_CAT_RE = {k: re.compile(v, re.I) for k, v in CATEGORIES.items()}

# Compact finance lexicon in the spirit of Loughran & McDonald (2011), headline-oriented.
POSITIVE = """beat beats beating tops topped exceeds exceeded surpass surpasses record raise raises raised
upgrade upgraded upgrades outperform buy gain gains gained jump jumps jumped surge surges surged soar soars
rally rallies rallied rise rises rising climb climbs climbed strong stronger strength boost boosts boosted
higher growth grows expands expansion approval approved approves wins win won awarded profit profitable
improve improves improved improvement upbeat bullish positive accelerate accelerates momentum dividend hike
buyback repurchase""".split()
NEGATIVE = """miss misses missed falls fell fall drop drops dropped plunge plunges plunged slump slumps slumped
sink sinks sank tumble tumbles tumbled decline declines declined lower lowers lowered cut cuts cutting
downgrade downgraded downgrades underperform sell weak weaker weakness loss losses lose loses warning warns
warned lawsuit sues sued probe investigation recall recalls halt halts delay delays delayed bankruptcy
default layoffs layoff resign resigns resigned fraud fine fined penalty bearish negative concern concerns
risk risks slowdown shortfall impairment writedown""".split()
_POS, _NEG = set(POSITIVE), set(NEGATIVE)
_TOKEN = re.compile(r"[a-z]+")


def headline_categories(headlines: pd.Series) -> pd.DataFrame:
    h = headlines.fillna("")
    out = pd.DataFrame({k: h.str.contains(r, regex=True) for k, r in _CAT_RE.items()}, index=h.index)
    both = out["analyst_up"] & out["analyst_down"]  # ambiguous headlines are neutralised
    out.loc[both, ["analyst_up", "analyst_down"]] = False
    return out


def lexicon_score(texts: pd.Series) -> pd.DataFrame:
    """Counts of positive/negative lexicon words and a bounded tone in [-1, 1]."""
    toks = texts.fillna("").str.lower().map(_TOKEN.findall)
    pos = toks.map(lambda t: sum(w in _POS for w in t)).astype("int16")
    neg = toks.map(lambda t: sum(w in _NEG for w in t)).astype("int16")
    tone = (pos - neg) / (pos + neg).replace(0, np.nan)
    return pd.DataFrame({"pos": pos, "neg": neg, "tone": tone.fillna(0.0)}, index=texts.index)


def word_count(texts: pd.Series) -> pd.Series:
    return texts.fillna("").str.split().str.len().fillna(0).astype("int32")
