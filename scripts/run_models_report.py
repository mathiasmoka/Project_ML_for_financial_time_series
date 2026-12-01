"""Model report -> reports/models_report.html (companion of reports/eda_report.html).

    python scripts/run_models_report.py

Reads only aggregates already in reports/ (metrics, training curves, splits, StockNet EDA), so it
runs anywhere plotly and pandas are installed; no data access needed.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from teanews.eda import models_report as MR  # noqa: E402

data = MR.load(ROOT)
page = MR.render(data)
out = ROOT / "reports" / "models_report.html"
out.write_text(page, encoding="utf-8")
print(f"wrote {out} ({len(page) / 2**20:.1f} MiB) from {len(data['datasets'])} dataset folders")
