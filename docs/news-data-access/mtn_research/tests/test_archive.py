"""Test du format ARCHIVE (sans attributs, sans ISIN, M<id>.xml, zips imbriqués an/mois/jour) + table ticker -> ISIN."""
import io, sys, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from mtn.stage1_corpus import _records_from_bytes, _flush, consolidate
from mtn.stage2_features import attach_isin_from_tickers
from mtn.io_utils import load_df

def arc_xml(h, dl, tic):
    return f'<Document><StoryType>Regular-Session</StoryType><TechnicalStory>FALSE</TechnicalStory><Metadata>STOK.MN\nUSUS.MN</Metadata><Headline>{h}</Headline><Body><p>{dl} (MT Newswires) -- text</p></Body><Tickers>{tic}</Tickers><Copyright>c</Copyright></Document>'
def live_xml(tid, rt, h, dl, tic, isin):
    return f'<Document ReleaseTime="{rt}" TransmissionID="{tid}" RevisionID="0" Retract="FALSE"><StoryType>Regular-Session</StoryType><TechnicalStory>FALSE</TechnicalStory><Metadata>STOK.MN</Metadata><Headline>{h}</Headline><Body><p>{dl} (MT Newswires) -- text</p></Body><Tickers>{tic}</Tickers><ISIN>{isin}</ISIN></Document>'

# archive imbriquée : noam.zip -> 2026/02/20260202.zip -> M*.xml
day = io.BytesIO()
with zipfile.ZipFile(day, "w") as z:
    z.writestr("M1.xml", arc_xml("Goldman Raises Price Target on Exxon to $120 From $110", "09:31 AM EST, 02/02/2026", "XOM"))
    z.writestr("M2.xml", arc_xml("Crude Oil Falls", "05:45 AM EST, 02/02/2026", "CLX1 USO"))
    z.writestr("M3.xml", arc_xml("Unknown Corp Cuts Outlook", "10:00 AM EST, 02/02/2026", "ZZZZ"))
    z.writestr("M4.xml", arc_xml("Bad time zone", "10:00 AM GMT, 02/02/2026", "XOM"))
    z.writestr("M5.xml", arc_xml("Overlap Story", "03:45 PM EST, 02/03/2026", "XOM"))
top = io.BytesIO()
with zipfile.ZipFile(top, "w") as z:
    z.writestr("2026/02/20260202.zip", day.getvalue())
stats, recs = {}, []
with zipfile.ZipFile(io.BytesIO(top.getvalue())) as zf:
    for n in zf.namelist():
        recs.extend(_records_from_bytes(n, zf.read(n), "noam-archive", stats))
assert len(recs) == 5, (len(recs), stats)
assert {r["tid"] for r in recs} == {f"noam-archive:M{i}" for i in range(1, 6)}
# live : même histoire que M5 (recouvrement) + XOM avec ISIN
lv = [r for r in (__import__("mtn.parse", fromlist=["parse_story"]).parse_story(x, "live", f"G{i}_0.xml") for i, x in enumerate([
    live_xml("G10", "2026/02/03 15:45:30", "Overlap Story", "03:45 PM EST, 02/03/2026", "XOM", "US30231G1022"),
    live_xml("G11", "2026/02/04 10:00:00", "Exxon Update", "10:00 AM EST, 02/04/2026", "XOM", "US30231G1022"),
    live_xml("G12", "2026/02/04 11:00:00", "Exxon Update 2", "11:00 AM EST, 02/04/2026", "XOM", "US30231G1022")]))]
out = Path(__import__("tempfile").mkdtemp()) / "corpus"
_flush(recs + lv, out, "s0")
df = consolidate(out, out.parent / "stories", log=print)
# M4 (GMT) retirée ; M5 dédoublonnée avec G10 (même minute, titre, tickers) -> on garde le live
assert "Bad time zone" not in set(df.headline)
ov = df[df.headline == "Overlap Story"]; assert len(ov) == 1 and ov.iloc[0].fmt == "live", ov
assert len(df) == 6, len(df)  # M1, M2, M3, G10 (= M5), G11, G12 ; M4 retirée

sto = df.copy()
for c in ("topics", "tickers", "isins"):
    pass
res = attach_isin_from_tickers(sto, log=print)
m1 = res[res.headline.str.startswith("Goldman")].iloc[0]; assert m1.isins == "US30231G1022", m1.isins          # XOM résolu
assert res[res.headline == "Crude Oil Falls"].iloc[0].isins == ""                                             # 2 tickers dont un futures : laissé
assert res[res.headline == "Unknown Corp Cuts Outlook"].iloc[0].isins == ""                                   # ticker inconnu du live : non résolu
print("archive : OK (tid, heure ET, fuseau inconnu retiré, recouvrement live/archive, ticker -> ISIN)")
