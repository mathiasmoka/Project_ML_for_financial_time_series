"""From raw stories and prices to the project's research tables.

Pipeline (``scripts/build_data.py`` runs it end to end, every step cached):

1. stories  : all MT Newswires story revisions 2016-01-01 -> 2026-11-20       (news.load_stories)
2. pubs     : one row per story (first revision, retracted stories dropped)   (news.first_publications)
3. links    : story x US ticker                                               (news.story_ticker_links)
4. candidates: the ``n_candidates`` US common shares / ADRs (Compustat TPCI 0 or F) with most
              *focused* stories (<= 3 tickers, i.e. not market wraps) -> prices (prices.load_prices)
5. calendar : NYSE sessions read from the candidates' prices                  (align.session_calendar)
6. universe : equity candidates with >= 95 % price coverage and focused news in >= 10 of the 11
              calendar years, one share class per company, ranked by focused news days; top
              ``UNIVERSE_SIZE``                                                (select_universe)
7. messages : universe links + headline, slot, release phase, categories, tone
8. panel    : universe x session grid with returns, the paper's label and news counts
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from . import align, config as C, news, prices, text


@dataclass
class ResearchData:
    universe: pd.DataFrame
    calendar: pd.DataFrame
    messages: pd.DataFrame
    panel: pd.DataFrame


def security_types(log: Callable = print) -> pd.DataFrame:
    """Compustat security master: current ticker, (gvkey, iid) and issue type TPCI."""
    path = C.cache_dir("prices") / "security_master_types.parquet"
    if path.exists():
        return pd.read_parquet(path)
    import maqi_data as maqi
    sm = maqi.read("security-master", columns=["GVKEY", "IID", "TIC", "TPCI", "EXCNTRY", "SECSTAT"], limit=None)
    sm.columns = [c.lower() for c in sm.columns]
    sm["key"] = sm["gvkey"].astype(str) + ":" + sm["iid"].astype(str)
    sm["tpci"] = sm["tpci"].astype(str)
    sm.to_parquet(path, index=False)
    log(f"  security master: {len(sm):,} securities")
    return sm


def ticker_coverage(links: pd.DataFrame) -> pd.DataFrame:
    """Per ticker: stories, distinct news days (slots), the same for *focused* stories (at most
    FOCUSED_MAX_TICKERS tickers, i.e. not market wraps), first/last story, active years."""
    l = links.dropna(subset=["slot"])
    f = l[l["n_tickers"] <= C.FOCUSED_MAX_TICKERS]
    g, gf = l.groupby("ticker"), f.groupby("ticker")
    cov = pd.DataFrame({
        "n_stories": g["transmission_id"].nunique(),
        "n_news_days": g["slot"].nunique(),
        "n_focused_stories": gf["transmission_id"].nunique(),
        "n_focused_days": gf["slot"].nunique(),
        "first_story": g["release_time"].min(),
        "last_story": g["release_time"].max(),
        "n_years": gf["slot"].agg(lambda s: s.dt.year.nunique()),
    })
    cov[["n_focused_stories", "n_focused_days", "n_years"]] = cov[["n_focused_stories", "n_focused_days", "n_years"]].fillna(0).astype(int)
    return cov.sort_values("n_focused_days", ascending=False)


def select_universe(cov: pd.DataFrame, px: pd.DataFrame, cal: pd.DataFrame, sm: pd.DataFrame,
                    size: int = C.UNIVERSE_SIZE, min_years: int | None = None) -> pd.DataFrame:
    """Eligible: common share or ADR, >= 95 % price coverage, focused news in >= (years - 1)
    calendar years. One share class per company (gvkey). Rank by focused news days."""
    n_years_sample = cal["session"].dt.year.nunique()
    min_years = n_years_sample - 1 if min_years is None else min_years
    pc = prices.price_coverage(px, pd.DatetimeIndex(cal["session"]))
    keys = px.drop_duplicates("ticker").set_index("ticker")[["key", "gvkey"]]
    cand = cov.join(pc, how="inner").join(keys, how="left")
    cand["tpci"] = cand["key"].map(sm.drop_duplicates("key").set_index("key")["tpci"])
    cand["is_equity"] = cand["tpci"].isin(C.EQUITY_TPCI)
    cand["eligible"] = (cand["is_equity"] & (cand["price_coverage"] >= C.MIN_PRICE_COVERAGE)
                        & (cand["n_years"] >= min_years))
    cand["rank"] = cand["n_focused_days"].rank(ascending=False, method="first")
    elig = cand[cand["eligible"]].sort_values("n_focused_days", ascending=False)
    elig = elig[~elig["gvkey"].duplicated()]  # GOOG / GOOGL: keep the better-covered class
    cand["in_universe"] = cand.index.isin(elig.index[:size])
    return cand.sort_values("rank")


def build_messages(pubs: pd.DataFrame, links: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    m = links[links["ticker"].isin(tickers)].merge(
        pubs[["transmission_id", "headline", "body_lead", "body_words", "story_type", "technical_story", "topics"]],
        on="transmission_id", how="left")
    cats = text.headline_categories(m["headline"])
    tone = text.lexicon_score(m["headline"])
    m = pd.concat([m, cats, tone], axis=1)
    m["headline_words"] = text.word_count(m["headline"])
    return m.sort_values(["ticker", "release_time"]).reset_index(drop=True)


def build_panel(px: pd.DataFrame, messages: pd.DataFrame, cal: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    sessions = pd.DatetimeIndex(cal["session"])
    grid = pd.MultiIndex.from_product([sorted(tickers), sessions], names=["ticker", "date"]).to_frame(index=False)
    cols = ["ticker", "date", "ret", "pa_close", "pa_high", "pa_low", "log_ret", "mcap", "dollar_volume", "volume"]
    panel = grid.merge(px[cols], on=["ticker", "date"], how="left")
    panel["label"] = prices.movement_label(panel["ret"])
    mkt = panel.groupby("date")["ret"].transform("mean")
    panel["mkt_ret"] = mkt
    panel["abn_ret"] = panel["ret"] - mkt

    m = messages.dropna(subset=["slot"]).assign(focused=lambda d: d["n_tickers"] <= C.FOCUSED_MAX_TICKERS)
    agg = m.groupby(["ticker", "slot"]).agg(
        n_news=("transmission_id", "nunique"),
        n_focused=("focused", "sum"),
        tone=("tone", "mean"),
        n_pos=("pos", "sum"), n_neg=("neg", "sum"),
        **{f"n_{c}": (c, "sum") for c in text.CATEGORIES},
    ).reset_index().rename(columns={"slot": "date"})
    panel = panel.merge(agg, on=["ticker", "date"], how="left")
    count_cols = [c for c in agg.columns if c.startswith("n_")]
    panel[count_cols] = panel[count_cols].fillna(0).astype("int32")
    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = panel.groupby("ticker", sort=False)
    # paper's lag window: news available at the close of td-1 that falls in slots td-5 .. td-1
    panel["n_news_lag"] = g["n_news"].transform(lambda x: x.shift(1).rolling(C.LAG_DAYS, min_periods=1).sum()).fillna(0)
    # feed holes: the slot of day t covers (close t-1, close t]; flag sessions overlapping a gap
    prev_close = cal["close_utc"].shift(1)
    miss = pd.Series(False, index=cal.index)
    for a, b in C.NEWS_GAPS_UTC:
        a, b = pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")
        miss |= (cal["close_utc"] > a) & (prev_close < b)
    missing_days = set(cal.loc[miss, "session"])
    panel["news_missing"] = panel["date"].isin(missing_days)
    panel["gap_in_lag"] = panel.groupby("ticker", sort=False)["news_missing"].transform(
        lambda x: x.shift(1).rolling(C.LAG_DAYS, min_periods=1).max()).fillna(0).astype(bool)
    panel["n_news_prev"] = g["n_news"].shift(1).fillna(0)
    panel["tone_prev"] = g["tone"].shift(1)
    panel["ret_next"] = g["ret"].shift(-1)
    panel["abn_ret_next"] = g["abn_ret"].shift(-1)
    panel["label_next"] = g["label"].shift(-1)
    return panel


def build_all(fs=None, n_candidates: int = 400, refresh: bool = False, log: Callable = print) -> ResearchData:
    out = C.cache_dir("research")
    names = ["universe", "calendar", "messages", "panel"]
    if not refresh and all((out / f"{n}.parquet").exists() for n in names):
        log("  research tables found in cache")
        return ResearchData(*(pd.read_parquet(out / f"{n}.parquet") for n in names))

    log("[1/7] stories (archive + clean delivery)")
    stories = news.load_stories(fs, refresh=refresh, log=log)
    log("[2/7] first publications and ticker links")
    pubs = news.first_publications(stories)
    links = news.story_ticker_links(pubs)
    us = links[links["is_us"]]
    log(f"  {len(pubs):,} stories, {len(links):,} ticker links, {us['ticker'].nunique():,} US tickers")
    log("[3/7] candidates: most-covered common shares / ADRs (focused stories), and their prices")
    sm = security_types(log=log)
    equity_tics = set(sm.loc[sm["tpci"].isin(C.EQUITY_TPCI), "tic"].dropna())
    focused = us[(us["n_tickers"] <= C.FOCUSED_MAX_TICKERS) & us["ticker"].isin(equity_tics)]
    top = focused.groupby("ticker")["transmission_id"].nunique().nlargest(n_candidates).index.tolist()
    px = prices.load_prices(top, cache_name=f"equity_candidates_{n_candidates}", refresh=refresh, log=log)
    log("[4/7] session calendar")
    cal = align.session_calendar(px)
    log(f"  {len(cal):,} sessions {cal['session'].min().date()} -> {cal['session'].max().date()}")
    log("[5/7] slots and universe")
    us = us.assign(slot=align.assign_slot(us["release_time"], cal),
                   phase=align.release_phase(us["release_time"], cal))
    cov = ticker_coverage(us[us["ticker"].isin(top)])
    uni = select_universe(cov, px, cal, sm)
    tickers = uni.index[uni["in_universe"]].tolist()
    log(f"  universe: {len(tickers)} tickers (of {len(uni)} candidates with prices; "
        f"{int(uni['eligible'].sum())} eligible)")
    log("[6/7] messages")
    msgs = build_messages(pubs, us, tickers)
    log(f"  {len(msgs):,} universe messages")
    log("[7/7] panel")
    panel = build_panel(px[px["ticker"].isin(tickers)], msgs, cal, tickers)
    log(f"  panel {panel.shape}, labelled share {panel['label'].notna().mean():.3f}")
    uni = uni.reset_index().rename(columns={"index": "ticker"})
    for name, df in zip(names, [uni, cal, msgs, panel]):
        df.to_parquet(out / f"{name}.parquet", index=False)
    return ResearchData(uni, cal, msgs, panel)
