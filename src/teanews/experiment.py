"""Shared loaders for the modelling scripts (all cached on the platform).

Datasets are pluggable. ``dataset="mtn"`` (default) is the MT Newswires x Compustat pipeline
(licensed, MaQI platform only). The public StockNet-format benchmarks of ``external.stocknet_format``
(``bigdata22``, ``acl18``, ``cikm18``) are converted into the same tables, then go through the same
split, model data, models and evaluation. Each dataset has its own namespace ("tag"):

    tag              cache                              predictions            reports
    mtn              ~/.cache/teanet/research           predictions/           reports/models/
    bigdata22_calendar ~/.cache/teanet/external/<tag>   predictions/<tag>/     reports/models/<tag>/
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import config as C, dataset, splits

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "reports" / "models"          # MT Newswires (kept for backward compatibility)
DATASET_CHOICES = ["mtn", "stocknet", "bigdata22", "acl18", "cikm18"]
# ``stocknet`` = the ORIGINAL StockNet release (external/stocknet_original.py), with StockNet's exact
# sample construction; its variant is the price feature set ("paper" eq. 10-11, or "stocknet").


def tag(ds: str = "mtn", tweet_rule: str = "calendar") -> str:
    """For ds="stocknet", ``tweet_rule`` carries the price feature set ("paper" or "stocknet")."""
    return "mtn" if ds == "mtn" else f"{ds}_{tweet_rule}"


def report_dir(ds: str = "mtn", tweet_rule: str = "calendar") -> Path:
    return REPORT_DIR if ds == "mtn" else REPORT_DIR / tag(ds, tweet_rule)


def dataset_splits(ds: str = "mtn") -> dict:
    if ds == "mtn":
        return splits.SPLITS
    if ds == "stocknet":
        from .external import stocknet_original as SO
        return SO.SPLITS
    from .external import stocknet_format as SF
    return SF.DATASETS[ds]["splits"]


def load_tables(ds: str = "mtn", tweet_rule: str = "calendar", refresh: bool = False, log=print) -> dict:
    """calendar, messages, panel (+ ohlc for external datasets) for a dataset."""
    if ds == "mtn":
        d = dataset.build_all(log=log)
        return {"calendar": d.calendar, "messages": d.messages, "panel": d.panel}
    from .external import stocknet_format as SF, stocknet_original as SO
    out_dir = C.cache_dir(f"external/{tag(ds, tweet_rule)}")
    names = ["calendar", "messages", "panel", "ohlc", "stats"] + (["samples"] if ds == "stocknet" else [])
    if refresh or not all((out_dir / f"{n}.parquet").exists() for n in names):
        tables = SO.build(tweet_rule, log=log) if ds == "stocknet" else SF.build(ds, tweet_rule, log=log)
        for n in names:
            tables[n].to_parquet(out_dir / f"{n}.parquet", index=False)
    return {n: pd.read_parquet(out_dir / f"{n}.parquet") for n in names}


def _samples_path(ds: str, tweet_rule: str) -> Path:
    if ds == "mtn":
        return C.cache_dir("research") / "samples.parquet"
    return C.cache_dir(f"external/{tag(ds, tweet_rule)}") / "samples.parquet"


def load_samples(refresh: bool = False, log=print, ds: str = "mtn", tweet_rule: str = "calendar") -> pd.DataFrame:
    path = _samples_path(ds, tweet_rule)
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    t = load_tables(ds, tweet_rule, refresh=refresh, log=log)
    sp = dataset_splits(ds)
    s = t["samples"] if ds == "stocknet" else splits.sample_index(t["panel"], splits=sp)
    s.to_parquet(path, index=False)
    summary = splits.split_summary(s, sp)
    rd = report_dir(ds, tweet_rule)
    rd.mkdir(parents=True, exist_ok=True)
    meta = {"dataset": ds, "tweet_rule": tweet_rule if ds != "mtn" else None, "splits": sp,
            "summary": summary.to_dict("records")}
    if "stats" in t:
        meta["build"] = t["stats"].to_dict("records")[0]
    (rd / "splits.json").write_text(json.dumps(meta, indent=1, default=str))
    if "eligible" in s:
        meta["summary_eligible"] = splits.split_summary(s[s["eligible"]], sp).to_dict("records")
        (rd / "splits.json").write_text(json.dumps(meta, indent=1, default=str))
    log(summary.to_string(index=False))
    return s


def load_model_data(text_field: str = "headline", refresh: bool = False, log=print, ds: str = "mtn",
                    tweet_rule: str = "calendar", glove: str | None = None):
    """GloVe defaults: Wikipedia 6B, except Twitter 27B for the original StockNet (as StockNet)."""
    from .teanet import data as D
    glove = glove or ("twitter" if ds == "stocknet" else "6B")
    name = f"md_{text_field}_lag{C.LAG_DAYS}" if ds == "mtn" else f"md_{tag(ds, tweet_rule)}_lag{C.LAG_DAYS}"
    if glove != "6B":
        name += f"_{glove}"
    md = None if refresh else D.load(name)
    if md is None:
        t = load_tables(ds, tweet_rule, log=log)
        if ds == "stocknet":
            md = D.build_model_data(t["panel"], t["messages"], t["calendar"], text_field="tokens", log=log,
                                    glove=glove, msg_select="first")
        else:
            md = D.build_model_data(t["panel"], t["messages"], t["calendar"], text_field=text_field, log=log,
                                    glove=glove)
        D.save(md, name)
    return md


def load_ohlc(ds: str = "mtn", tweet_rule: str = "calendar") -> pd.DataFrame:
    """Adjusted open/high/low/close for the trading simulation."""
    if ds == "mtn":
        from . import evaluation
        return evaluation.load_ohlc()
    return load_tables(ds, tweet_rule)["ohlc"]
