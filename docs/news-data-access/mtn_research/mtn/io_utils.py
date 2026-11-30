"""Lecture/écriture de DataFrames : Parquet si pyarrow est présent, sinon pickle (tests locaux)."""
from __future__ import annotations
from pathlib import Path
import pandas as pd

try:
    import pyarrow  # noqa: F401
    HAS_ARROW = True
except Exception:  # pragma: no cover
    HAS_ARROW = False


def _path(p, stem_only=False):
    p = Path(p)
    return p.with_suffix(".parquet" if HAS_ARROW else ".pkl")


def save_df(df: pd.DataFrame, path) -> Path:
    p = _path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    if HAS_ARROW:
        df.to_parquet(tmp, index=False)
    else:
        df.to_pickle(tmp)
    tmp.replace(p)  # écriture atomique : un fichier présent est un fichier complet
    return p


def exists_df(path) -> bool:
    return _path(path).exists()


def load_df(path) -> pd.DataFrame:
    p = _path(path)
    return pd.read_parquet(p) if HAS_ARROW else pd.read_pickle(p)
