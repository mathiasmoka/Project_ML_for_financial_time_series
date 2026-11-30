"""Panel de prix Compustat -> (key, isin, cusip9, date, ret, prc, vol).

Schéma réel (CONVENTIONS.md du projet MaQI) :
  s3://maqi-sp-clean/schema=ohlcv-daily/year=YYYY/month=MM/part-*.parquet
      gvkey, iid, ticker, date, open, high, low, close, volume, adj_factor (AJEXDI), currency
  s3://maqi-sp-clean/reference/security_master.parquet
      GVKEY, IID, IBTIC, CUSIP, ISIN, EXCHG, EXCNTRY, SECSTAT, DSCI, TPCI, ...
Pas de colonne de rendement : on calcule le rendement de PRIX ajusté des splits, close/adj_factor (les dividendes
sont ignorés : sur un horizon de 1 à 6 jours, l'écart avec le rendement total est négligeable ; à signaler dans le papier).
Voie alternative : un fichier déjà prêt (`--prices-file`) avec isin, cusip9, date, ret, prc, vol.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OHLCV = "maqi-sp-clean/schema=ohlcv-daily"
SECMASTER = "maqi-sp-clean/reference/security_master.parquet"


def compute_returns(px: pd.DataFrame, max_gap_days: int = 5) -> pd.DataFrame:
    """px : key, date, close, volume, adj_factor -> ajoute ret, prc (non ajusté), vol (ajusté des splits)."""
    px = px.sort_values(["key", "date"]).copy()
    adj = px.adj_factor.where(px.adj_factor > 0, 1.0).fillna(1.0)
    px["adj_close"] = px.close / adj
    px["vol"] = px.volume * adj  # volume converti en actions « d'aujourd'hui »
    px["prc"] = px.close
    ret = px.groupby("key").adj_close.pct_change()
    gap = px.groupby("key").date.diff().dt.days
    px["ret"] = ret.where(gap <= max_gap_days)  # pas de rendement à travers un trou de données
    px.loc[(px.ret.abs() > 1.0), "ret"] = np.nan  # |r| > 100 % : erreur de donnée ou split mal ajusté
    return px


def build_price_panel(fs, start="2023-01-01", ohlcv=OHLCV, secmaster=SECMASTER, log=print) -> pd.DataFrame:
    import pyarrow as pa
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq
    sec = pq.read_table(secmaster, filesystem=fs).to_pandas()
    sec.columns = [c.lower() for c in sec.columns]
    log(f"  security_master : {len(sec):,} lignes, colonnes {list(sec.columns)[:14]}")
    if "tpci" in sec:  # actions ordinaires uniquement (TPCI = '0'), si l'info existe
        n0 = len(sec)
        common = sec[sec.tpci.astype(str) == "0"]
        if len(common) > 0.2 * n0:
            sec = common
    sec = sec.drop_duplicates(["gvkey", "iid"])
    sec["isin"] = sec["isin"].astype(str).str.upper() if "isin" in sec.columns else ""
    d = ds.dataset(ohlcv, filesystem=fs, format="parquet", partitioning="hive")
    cols = [c for c in ["gvkey", "iid", "date", "close", "volume", "adj_factor"] if c in d.schema.names]
    t = d.to_table(columns=cols, filter=ds.field("date") >= pa.scalar(pd.Timestamp(start).date()))
    px = t.to_pandas()
    px["date"] = pd.to_datetime(px["date"])
    log(f"  ohlcv-daily depuis {start} : {len(px):,} lignes")
    if "adj_factor" not in px:
        px["adj_factor"] = 1.0
    px["key"] = px.gvkey.astype(str) + "-" + px.iid.astype(str)
    px = compute_returns(px)
    sec["key"] = sec.gvkey.astype(str) + "-" + sec.iid.astype(str)
    sec["cusip9"] = sec.cusip.astype(str).str.upper().str.slice(0, 9)
    out = px.merge(sec[["key", "isin", "cusip9"]], on="key", how="inner")
    out = out[out.ret.notna() & out.prc.notna()]
    log(f"  panel de prix : {len(out):,} lignes, {out.key.nunique():,} titres, {out.date.min().date()} -> {out.date.max().date()}")
    return out[["key", "isin", "cusip9", "date", "ret", "prc", "vol"]]
