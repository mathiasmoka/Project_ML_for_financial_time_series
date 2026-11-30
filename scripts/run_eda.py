"""Exploratory data analysis -> reports/eda_report.html (+ reports/eda_stats.json).

    python scripts/run_eda.py            # compute aggregates (cached) and render the report
    python scripts/run_eda.py --recompute

Run on the MaQI platform after scripts/build_data.py. The HTML and JSON contain aggregates only
(counts, shares, means, quantiles), which the MaQI usage policy allows to leave the environment.
"""
from __future__ import annotations

import argparse
import importlib
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from teanews import config as C, dataset, news  # noqa: E402
from teanews.eda import notes as notes_mod, report, stats  # noqa: E402

SPLITS = {"train": ("2016-01-01", "2022-12-31"), "validation": ("2023-01-01", "2023-12-31"),
          "test": ("2024-01-01", "2026-11-20")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true", help="recompute the aggregates")
    ap.add_argument("--out", default=str(ROOT / "reports"))
    a = ap.parse_args()
    cache = C.cache_dir() / "eda_aggregates.pkl"
    t0 = time.time()
    if cache.exists() and not a.recompute:
        agg = pickle.loads(cache.read_bytes())
    else:
        d = dataset.build_all()
        stories = news.load_stories()
        print(f"loaded tables in {time.time() - t0:.0f}s")
        cs = stats.corpus(stories, d.calendar)
        print(f"corpus stats {time.time() - t0:.0f}s")
        del stories
        ps = stats.prices_and_labels(d.panel, d.universe)
        ls = stats.links_news_prices(d.panel, d.messages)
        sp = stats.split_summary(d.panel, SPLITS)
        p = d.panel.dropna(subset=["ret"])
        meta = {"px_first": str(p["date"].min().date()), "px_last": str(p["date"].max().date()), "px_rows": len(p)}
        agg = {"corpus": cs, "prices": ps, "links": ls, "splits": sp, "meta": meta}
        cache.write_bytes(pickle.dumps(agg))
        print(f"aggregates computed in {time.time() - t0:.0f}s")
    importlib.reload(notes_mod)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    page = report.render(agg["corpus"], agg["prices"], agg["links"], agg["splits"], agg["meta"], notes_mod.NOTES)
    (out / "eda_report.html").write_text(page, encoding="utf-8")
    (out / "eda_stats.json").write_text(json.dumps(report.to_jsonable(agg), indent=1, default=str), encoding="utf-8")
    print(f"wrote {out / 'eda_report.html'} ({len(page) / 2**20:.1f} MiB) and eda_stats.json in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
