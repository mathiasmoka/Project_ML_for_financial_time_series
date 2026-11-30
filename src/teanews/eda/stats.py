"""EDA computations. Every function returns AGGREGATES only (counts, shares, means, quantiles):
the report built from them may leave the MaQI working environment, the records may not."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from .. import align, config as C, news, text


def _share(s: pd.Series) -> pd.Series:
    return s / s.sum()


def mean_ci(x: pd.Series) -> tuple[float, float, int]:
    x = x.dropna()
    n = len(x)
    if n < 2:
        return (float(x.mean()) if n else np.nan, np.nan, n)
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(n)), n


def binned(df: pd.DataFrame, by: str, bins: list, labels: list, y: str) -> pd.DataFrame:
    b = pd.cut(df[by], bins=bins, labels=labels, right=True)
    rows = []
    for lab in labels:
        m, ci, n = mean_ci(df.loc[b == lab, y])
        rows.append({"bin": lab, "mean": m, "ci": ci, "n": n})
    return pd.DataFrame(rows)


# --- 1. Corpus ---------------------------------------------------------------------------------
def corpus(stories: pd.DataFrame, cal: pd.DataFrame) -> dict:
    out: dict = {}
    out["n_revisions"] = len(stories)
    out["n_retract_rows"] = int(stories["retract"].sum())
    out["n_by_source"] = stories["source"].value_counts().to_dict()
    pubs = news.first_publications(stories)
    out["n_stories"] = len(pubs)
    out["n_revised"] = int((pd.to_numeric(stories["revision_id"], errors="coerce") > 0).sum())
    out["first"], out["last"] = str(pubs["release_time"].min()), str(pubs["release_time"].max())

    month = pubs["release_time"].dt.tz_convert(C.NY_TZ).dt.tz_localize(None).dt.to_period("M").dt.to_timestamp()
    out["monthly"] = pubs.groupby([month.rename("month"), "source"]).size().unstack(fill_value=0)
    ny = pubs["release_time"].dt.tz_convert(C.NY_TZ)
    out["hour"] = _share(ny.dt.hour.value_counts().sort_index())
    out["weekday"] = _share(ny.dt.dayofweek.value_counts().sort_index())
    in_cal = pubs["release_time"] <= cal["close_utc"].max()
    phase = align.release_phase(pubs.loc[in_cal, "release_time"], cal)
    out["phase"] = _share(phase.value_counts())
    year = ny.dt.year
    out["story_type_year"] = pd.crosstab(year, pubs["story_type"].replace("", "(none)"), normalize="index")
    out["technical_share"] = float(pubs["technical_story"].mean())

    ntick = pubs["tickers"].str.split().str.len().fillna(0).astype(int)
    out["tickers_per_story"] = _share(pd.cut(ntick, [-1, 0, 1, 2, 3, 5, 10, 10_000],
                                             labels=["0", "1", "2", "3", "4-5", "6-10", ">10"]).value_counts().sort_index())
    links = news.story_ticker_links(pubs)
    out["links_us_share"] = float(links["is_us"].mean())
    us = links[links["is_us"]]
    per_t = us.groupby("ticker")["transmission_id"].nunique().sort_values(ascending=False)
    out["n_us_tickers"] = int(len(per_t))
    cum = per_t.cumsum() / per_t.sum()
    out["lorenz"] = pd.DataFrame({"ticker_share": np.arange(1, len(per_t) + 1) / len(per_t), "story_share": cum.values})
    out["top_tickers"] = per_t.head(25)
    usf = us[us["n_tickers"] <= C.FOCUSED_MAX_TICKERS]
    out["top_tickers_focused"] = usf.groupby("ticker")["transmission_id"].nunique().nlargest(25)
    out["focused_link_share"] = float((us["n_tickers"] <= C.FOCUSED_MAX_TICKERS).mean())
    out["stories_with_us_ticker"] = float(pubs["transmission_id"].isin(us["transmission_id"]).mean())

    hw = text.word_count(pubs["headline"])
    out["headline_words_hist"] = _share(hw.clip(upper=45).value_counts().sort_index())
    out["headline_words_q"] = hw.quantile([0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_dict()
    out["headline_over_40"] = float((hw > C.MAX_WORDS).mean())
    bw = pubs["body_words"]
    labels = ["0-1", "2-9", "10-24", "25-49", "50-99", "100-199", "200-499", "500-999", "1000+"]
    out["body_words_hist"] = _share(pd.cut(bw, [-1, 1, 9, 24, 49, 99, 199, 499, 999, 10**9], labels=labels)
                                    .value_counts().reindex(labels))
    out["body_words_q"] = bw.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).to_dict()
    out["body_empty_share"] = float((bw <= 1).mean())

    codes = Counter()
    for t in pubs["topics"].dropna():
        codes.update(t.split())
    out["topics_top"] = pd.Series(dict(codes.most_common(25))) / len(pubs)
    cats = text.headline_categories(pubs["headline"])
    out["categories_year"] = cats.groupby(year.values).mean()
    out["categories_all"] = cats.mean()
    return out


# --- 2. Universe and prices ---------------------------------------------------------------------
def prices_and_labels(panel: pd.DataFrame, universe: pd.DataFrame) -> dict:
    out: dict = {}
    p = panel.dropna(subset=["ret"])
    out["n_obs"] = len(p)
    r = p["ret"]
    out["ret_moments"] = {"mean": r.mean(), "std": r.std(), "skew": r.skew(), "kurt_excess": r.kurt(),
                          "q01": r.quantile(0.01), "q99": r.quantile(0.99)}
    edges = np.arange(-0.10, 0.1001, 0.0025)
    h, e = np.histogram(r.clip(-0.0999, 0.0999), bins=edges)
    out["ret_hist"] = pd.DataFrame({"mid": (e[:-1] + e[1:]) / 2, "density": h / h.sum() / 0.0025})
    lab = p["label"].map({1.0: "up", 0.0: "down"}).fillna("dropped")
    out["label_share"] = _share(lab.value_counts())
    out["label_year"] = pd.crosstab(p["date"].dt.year, lab, normalize="index")[["down", "dropped", "up"]]
    lp = p.dropna(subset=["label"])
    out["up_share_labelled"] = float(lp["label"].mean())
    out["n_labelled"] = len(lp)

    vol = p.groupby("date")["ret"].apply(lambda x: x.abs().mean())
    out["xs_abs_ret"] = vol.rolling(21, min_periods=10).mean()
    acf = {"ret": [], "abs_ret": []}
    for k in range(1, 11):
        g = panel.groupby("ticker", sort=False)
        acf["ret"].append(panel["ret"].corr(g["ret"].shift(k)))
        acf["abs_ret"].append(panel["ret"].abs().corr(g["ret"].shift(k).abs()))
    out["acf"] = pd.DataFrame(acf, index=range(1, 11))
    g = panel.groupby("ticker", sort=False)
    prev = g["label"].shift(1)
    both = panel["label"].notna() & prev.notna()
    out["p_up_given_prev"] = {"after_up": float(panel.loc[both & (prev == 1), "label"].mean()),
                              "after_down": float(panel.loc[both & (prev == 0), "label"].mean())}
    u = universe[universe["in_universe"]]
    out["universe_table"] = u[["ticker", "tpci", "n_focused_stories", "n_focused_days", "n_stories", "n_years",
                               "price_coverage"]].sort_values("n_focused_days", ascending=False).reset_index(drop=True)
    out["universe_adr_share"] = float((u["tpci"] == "F").mean())
    eq = universe["is_equity"]
    cov_ok = universe["price_coverage"] >= C.MIN_PRICE_COVERAGE
    out["universe_funnel"] = {
        "candidates with prices (top focused coverage)": int(len(universe)),
        "common share or ADR": int(eq.sum()),
        "+ price coverage >= 95 %": int((eq & cov_ok).sum()),
        "+ focused news in >= 10 of 11 years": int(universe["eligible"].sum()),
        "universe (top by focused news days, 1 class per company)": int(universe["in_universe"].sum()),
    }
    elig = universe[universe["eligible"]].sort_values("rank")
    dup_class = set(elig.loc[elig["gvkey"].duplicated(), "ticker"])
    excl = universe[~universe["in_universe"]].nsmallest(15, "rank").copy()
    excl["reason"] = np.select(
        [~excl["is_equity"], excl["price_coverage"] < C.MIN_PRICE_COVERAGE,
         excl["n_years"] < universe["n_years"].max() - 1, excl["ticker"].isin(dup_class)],
        ["not a common share / ADR", "price coverage < 95 %", "news gap (ticker change?)", "second share class"],
        "ranked below the top-100 cutoff")
    out["excluded_top"] = excl[["ticker", "tpci", "n_focused_stories", "n_years", "price_coverage", "reason"]].reset_index(drop=True)
    return out


# --- 3. News <-> prices ---------------------------------------------------------------------------
NEWS_BINS = [-1, 0, 1, 3, 7, 15, 10_000]
NEWS_LABELS = ["0", "1", "2-3", "4-7", "8-15", "16+"]


def links_news_prices(panel: pd.DataFrame, messages: pd.DataFrame) -> dict:
    out: dict = {}
    q = panel.copy()  # full ticker x session grid: shifts below move by sessions, not by rows
    q["abs_abn"] = q["abn_ret"].abs()
    out["n_missing_days"] = int(q.loc[q["news_missing"], "date"].nunique())
    # stock-days inside a feed hole carry no information about news: excluded below
    q.loc[q["news_missing"], ["n_news", "abs_abn"]] = np.nan
    p = q[q["ret"].notna() & ~q["news_missing"] & ~q["gap_in_lag"]]
    out["news_day_share"] = float((p["n_news"] > 0).mean())
    out["n_news_dist"] = _share(pd.cut(p["n_news"], NEWS_BINS, labels=NEWS_LABELS).value_counts().sort_index())
    out["n_news_q"] = p.loc[p["n_news"] > 0, "n_news"].quantile([0.5, 0.9, 0.99]).to_dict()
    out["over_30_share"] = float((p["n_news"] > C.MAX_MESSAGES).mean())
    lab = p.dropna(subset=["label"])
    out["lag_text_share"] = float((lab["n_news_lag"] > 0).mean())
    out["lag_text_year"] = (lab["n_news_lag"] > 0).groupby(lab["date"].dt.year).mean()
    out["lag_count_q"] = lab["n_news_lag"].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).to_dict()

    out["abs_abn_by_news"] = binned(p, "n_news", NEWS_BINS, NEWS_LABELS, "abs_abn")
    out["abs_abn_by_prev_news"] = binned(p, "n_news_prev", NEWS_BINS, NEWS_LABELS, "abs_abn")

    # lead-lag: Spearman corr(n_news_t, |abn ret|_{t+k}) pooled over ticker-days
    g = q.groupby("ticker", sort=False)
    ll = {}
    for k in range(-5, 6):
        y = g["abs_abn"].shift(-k)
        m = y.notna() & q["ret"].notna() & q["n_news"].notna()
        ll[k] = float(np.corrcoef(q.loc[m, "n_news"].rank(), y[m].rank())[0, 1])
    out["leadlag"] = pd.Series(ll)

    # tone of the news known at t-1 close -> day-t movement
    nt = p[(p["n_news_prev"] > 0) & p["tone_prev"].notna()].copy()
    nt["tone_bin"] = pd.cut(nt["tone_prev"], [-1.01, -0.2, 0.2, 1.01], labels=["negative", "neutral", "positive"])
    rows = []
    for b in ["negative", "neutral", "positive"]:
        s = nt[nt["tone_bin"] == b]
        m, ci, n = mean_ci(s["abn_ret"])
        lb = s["label"].dropna()
        rows.append({"tone": b, "abn_ret_mean": m, "abn_ret_ci": ci, "n": n,
                     "p_up": float(lb.mean()) if len(lb) else np.nan, "n_labelled": len(lb)})
    out["tone_next"] = pd.DataFrame(rows)
    # same-slot tone -> same-day reaction (contemporaneous)
    nc = p[p["n_news"] > 0].copy()
    nc["tone_bin"] = pd.cut(nc["tone"], [-1.01, -0.2, 0.2, 1.01], labels=["negative", "neutral", "positive"])
    out["tone_same"] = nc.groupby("tone_bin", observed=False)["abn_ret"].agg(["mean", "count"]).reset_index()

    # event study around headline categories (day 0 = slot of the story)
    cats = ["analyst_up", "analyst_down", "earnings", "m_and_a"]
    shifts = {k: g["abn_ret"].shift(-k) for k in range(-5, 6)}
    car = {}
    for c in cats:
        ev = (q[f"n_{c}"] > 0) & q["ret"].notna()
        mean_k = pd.Series({k: shifts[k][ev].mean() for k in range(-5, 6)})
        car[c] = mean_k.cumsum()
        out[f"n_events_{c}"] = int(ev.sum())
    out["car"] = pd.DataFrame(car)

    # message-level descriptors in the universe
    out["msg_phase"] = _share(messages["phase"].value_counts())
    out["msg_ntick"] = _share(pd.cut(messages["n_tickers"], [0, 1, 2, 5, 10_000],
                                     labels=["1", "2", "3-5", "6+"]).value_counts().sort_index())
    out["msg_headline_words_q"] = messages["headline_words"].quantile([0.5, 0.9, 0.99]).to_dict()
    return out


def split_summary(panel: pd.DataFrame, splits: dict[str, tuple[str, str]]) -> pd.DataFrame:
    rows = []
    lab = panel.dropna(subset=["label"])
    for name, (a, b) in splits.items():
        s = lab[(lab["date"] >= a) & (lab["date"] <= b)]
        ok = s[~s["gap_in_lag"]]
        rows.append({"split": name, "from": a, "to": b, "sessions": s["date"].nunique(), "samples": len(s),
                     "up_share": s["label"].mean(), "with_lag_news": (ok["n_news_lag"] > 0).mean(),
                     "in_feed_gap": int(s["gap_in_lag"].sum())})
    return pd.DataFrame(rows)
