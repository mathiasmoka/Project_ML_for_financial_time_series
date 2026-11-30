import sys, shutil, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.synth import make, LocalFS
from mtn import stage1_corpus, stage2_features, stage3_panel, stage4_analysis, stage4_pt
from mtn.io_utils import load_df

tmp = Path(tempfile.mkdtemp())
t0 = time.time()
prices, n = make(tmp)
print(f"simulé : {n} dépêches, {len(prices)} lignes de prix ({time.time()-t0:.0f}s)")
fs = LocalFS(tmp)
data = tmp / "data"
st = stage1_corpus.run(fs, "mtn-bucket", data)
assert st is not None
stories = load_df(data / "stories"); print("stories", len(stories), "attendu ~", n)
feat = stage2_features.build_features(stories, data / "features")
panel = stage3_panel.build_panel(feat, prices, data / "panel")
linked = load_df(data / "panel_linked")
res = stage4_pt.run(panel, linked, tmp / "results" / "pt")
import pandas as pd
pd.set_option("display.width", 200)
print(res["models"][res["models"]["var"].isin(["rev_z","rev_pos","rev_neg","rev_x_nov","rev_x_crowd","nov_z","crowd_z"])].round(3).to_string())
print(res["quintiles"].round(2).to_string())
x = stage4_analysis.run_all(panel, tmp / "results" / "extra", log=lambda *a: None)
shutil.copytree(tmp / "results", Path(sys.argv[1]) if len(sys.argv) > 1 else tmp / "keep", dirs_exist_ok=True)
