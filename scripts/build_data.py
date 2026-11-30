"""Build (or refresh) every cached research table on the MaQI platform.

    python scripts/build_data.py              # build what is missing (first run ~15-25 min)
    python scripts/build_data.py --refresh    # rebuild everything
    python scripts/build_data.py --purge      # delete the private cache (~/.cache/teanet)

Must run inside a MaQI working environment (platform JupyterLab or Colab): the data may not
leave it. Nothing here writes to a bucket.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from teanews import config as C, dataset  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="rebuild all cached tables")
    ap.add_argument("--purge", action="store_true", help="delete the private cache and exit")
    ap.add_argument("--candidates", type=int, default=400, help="most-covered US tickers to price")
    a = ap.parse_args()
    if a.purge:
        root = C.cache_dir()
        shutil.rmtree(root, ignore_errors=True)
        print(f"deleted {root}")
        return
    t0 = time.time()
    d = dataset.build_all(n_candidates=a.candidates, refresh=a.refresh)
    print(f"done in {(time.time() - t0) / 60:.1f} min | universe {int(d.universe['in_universe'].sum())} tickers, "
          f"{len(d.calendar)} sessions, {len(d.messages):,} messages, panel {d.panel.shape}")


if __name__ == "__main__":
    main()
