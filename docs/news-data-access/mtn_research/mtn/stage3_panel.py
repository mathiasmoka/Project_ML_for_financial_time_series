"""Étape 3 : lien dépêches -> titres Compustat -> panel titre-jour.

Calendrier : horodatage MT Newswires supposé en heure de New York (la ligne datée du corps indique EDT/EST).
Une dépêche publiée à partir de 16h00 ou un jour sans séance est rattachée à la séance SUIVANTE : jamais de
fenêtre qui commence avant que l'information soit publique.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .io_utils import save_df


def assign_trade_date(release_time: pd.Series, trading_days: np.ndarray, close_hour: float = 16.0) -> pd.Series:
    rt = release_time
    hour = rt.dt.hour + rt.dt.minute / 60.0
    day = rt.dt.normalize().values.astype("datetime64[ns]")
    after = (hour >= close_hour).values
    shift = np.where(after, 1, 0).astype("timedelta64[D]")
    cutoff = day + shift  # premier jour calendaire éligible
    idx = np.searchsorted(trading_days, cutoff, side="left")
    ok = idx < len(trading_days)
    out = np.full(len(rt), np.datetime64("NaT"), dtype="datetime64[ns]")
    out[ok] = trading_days[idx[ok]]
    return pd.Series(out, index=rt.index)


def _trailing_mean_lag(x: pd.Series, key: pd.Series, window: int, minp: int) -> pd.Series:
    """Moyenne mobile des `window` valeurs PRÉCÉDENTES (t exclu) au sein de chaque titre."""
    return x.groupby(key).transform(lambda s: s.shift(1).rolling(window, min_periods=minp).mean())


def build_panel(feat: pd.DataFrame, prices: pd.DataFrame, out_path, min_price: float = 5.0, log=print):
    prices = prices.sort_values(["key", "date"]).copy()
    n_isin = feat.isin_code.nunique()
    m = feat.copy(); m["key"] = np.nan
    if "isin" in prices.columns:
        bi = prices[prices["isin"].fillna("") != ""].drop_duplicates("isin")
        m["key"] = m.isin_code.map(dict(zip(bi["isin"], bi["key"])))
    miss = m.key.isna()
    cus = prices.drop_duplicates("cusip9").set_index("cusip9").key
    m.loc[miss, "key"] = m.loc[miss, "cusip9"].map(cus)  # repli : CUSIP9 contenu dans l'ISIN
    feat = m.dropna(subset=["key"]).copy()
    cov = feat.isin_code.nunique() / max(n_isin, 1)
    log(f"stage3 : {feat.isin_code.nunique()}/{n_isin} ISIN appariés ({cov:.0%}), {len(feat):,} lignes de dépêches conservées")
    if cov < 0.5:
        log("  ATTENTION : couverture < 50 % -> vérifier la clé de lien (ISIN/CUSIP) avant d'interpréter les résultats")
    days = np.sort(prices.date.unique())
    feat["trade_date"] = assign_trade_date(feat.release_time, days)
    feat = feat.dropna(subset=["trade_date"])
    save_df(feat, str(out_path) + "_linked")  # niveau dépêche : sert à l'analyse des révisions d'objectif

    g = feat.groupby(["key", "trade_date"])
    agg = g.agg(
        n_stories=("tid", "nunique"), novelty_mean=("novelty", "mean"), novelty_max=("novelty", "max"),
        novelty_min=("novelty", "min"), first_news=("n_prior", lambda s: int((s == 0).any())),
        pt_up=("pt_up", "max"), pt_down=("pt_down", "max"), upgrade=("upgrade", "max"),
        downgrade=("downgrade", "max"), initiate=("initiate", "max"), earnings=("earnings", "max"),
        ma=("ma", "max"), analyst_pos=("analyst_pos", "max"), analyst_neg=("analyst_neg", "max"),
        analyst_any=("analyst_any", "max"),
    ).reset_index().rename(columns={"trade_date": "date"})

    p = prices.merge(agg, on=["key", "date"], how="left")
    fill0 = ["n_stories", "first_news", "pt_up", "pt_down", "upgrade", "downgrade", "initiate", "earnings",
             "ma", "analyst_pos", "analyst_neg", "analyst_any"]
    p[fill0] = p[fill0].fillna(0).astype(float)
    p = p.sort_values(["key", "date"]).reset_index(drop=True)

    # variables de marché
    p["ar"] = p.ret - p.groupby("date").ret.transform("median")  # rendement anormal = r - médiane transversale
    p["absar"] = p.ar.abs()
    p["logvol"] = np.log1p(p.vol.clip(lower=0))
    p["dvol"] = p.prc * p.vol
    p["size_proxy"] = np.log1p(_trailing_mean_lag(p.dvol, p.key, 60, 20))
    p["lvol_abn"] = p.logvol - _trailing_mean_lag(p.logvol, p.key, 60, 20)
    mean_n = _trailing_mean_lag(p.n_stories, p.key, 60, 20)
    p["abn_intensity"] = np.log1p(p.n_stories) - np.log1p(mean_n)

    k = p.key
    p["absar_l1"] = p.groupby(k).absar.shift(1)
    p["absar_f1"] = p.groupby(k).absar.shift(-1)
    p["ar_f1"] = p.groupby(k).ar.shift(-1)
    p["lvol_abn_f1"] = p.groupby(k).lvol_abn.shift(-1)
    p["lvol_abn_l1"] = p.groupby(k).lvol_abn.shift(1)
    p = p[(p.prc >= min_price) & p.ret.notna()]
    save_df(p, out_path)
    log(f"  panel titre-jour : {len(p):,} lignes ; {int((p.n_stories > 0).sum()):,} avec dépêche ; "
        f"{int(p.analyst_any.sum()):,} avec action d'analyste")
    return p
