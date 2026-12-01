"""Shared loaders for the modelling scripts (all cached on the platform)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import config as C, dataset, splits

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "reports" / "models"


def load_samples(refresh: bool = False, log=print) -> pd.DataFrame:
    path = C.cache_dir("research") / "samples.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    d = dataset.build_all(log=log)
    s = splits.sample_index(d.panel)
    s.to_parquet(path, index=False)
    summary = splits.split_summary(s)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "splits.json").write_text(json.dumps({"splits": splits.SPLITS,
                                                        "summary": summary.to_dict("records")}, indent=1, default=str))
    log(summary.to_string(index=False))
    return s


def load_model_data(text_field: str = "headline", refresh: bool = False, log=print):
    from .teanet import data as D
    name = f"md_{text_field}_lag{C.LAG_DAYS}"
    md = None if refresh else D.load(name)
    if md is None:
        d = dataset.build_all(log=log)
        md = D.build_model_data(d.panel, d.messages, d.calendar, text_field=text_field, log=log)
        D.save(md, name)
    return md
