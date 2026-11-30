"""Point d'entrée.   python run_pipeline.py --help
Étapes : 1 corpus XML | 2 features texte | 3 lien prix + panel | 4 analyse.
Chaque étape lit la sortie de la précédente dans --data ; on peut donc relancer une étape seule."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from mtn import stage1_corpus, stage2_features, stage3_panel, stage4_analysis, stage4_pt
from mtn.io_utils import load_df, exists_df


def get_fs():
    import s3fs  # utilise vos variables AWS_* ; endpoint Wasabi
    import os
    return s3fs.S3FileSystem(client_kwargs={"endpoint_url": os.environ.get("WASABI_ENDPOINT", "https://s3.eu-central-1.wasabisys.com")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="1,2,3,4")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--bucket", default="maqi-newswires")
    ap.add_argument("--live-limit", type=int, default=None, help="n'utiliser que les N premiers XML live (test)")
    ap.add_argument("--no-archives", action="store_true")
    ap.add_argument("--prices-file", default=None, help="panel de prix prêt (isin,cusip9,date,ret,prc,vol[,key])")
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--window-days", type=int, default=30)
    ap.add_argument("--extra", action="store_true", help="ajoute les analyses secondaires H1/H2/OOS (attention, nouveauté, prédiction)")
    a = ap.parse_args()
    data, st = Path(a.data), set(a.stages.split(","))
    if "1" in st:
        stage1_corpus.run(get_fs(), a.bucket, data, live_limit=a.live_limit, archives=not a.no_archives)
    if "2" in st:
        stories = load_df(data / "stories")
        stage2_features.build_features(stories, data / "features", window_days=a.window_days)
    if "3" in st:
        feat = load_df(data / "features")
        if a.prices_file:
            prices = pd.read_parquet(a.prices_file) if a.prices_file.endswith(".parquet") else pd.read_csv(a.prices_file, parse_dates=["date"])
            if "key" not in prices: prices["key"] = prices["cusip9"]
            if "isin" not in prices: prices["isin"] = ""
        else:
            from mtn import prices as pr
            prices = pr.build_price_panel(get_fs(), start=a.start)
            from mtn.io_utils import save_df; save_df(prices, data / "prices")
        stage3_panel.build_panel(feat, prices, data / "panel")
    if "4" in st:
        panel = load_df(data / "panel")
        stage4_pt.run(panel, load_df(data / "panel_linked"), Path(a.results) / "pt")
        if a.extra:
            stage4_analysis.run_all(panel, Path(a.results) / "extra")


if __name__ == "__main__":
    main()
