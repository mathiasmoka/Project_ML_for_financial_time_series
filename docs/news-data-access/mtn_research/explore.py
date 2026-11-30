"""Diagnostics à lancer AVANT le pipeline (2-3 minutes) : python explore.py
Imprime : balises XML présentes, contenu des archives, formats des tickers/ISIN, buckets de prix/Compustat.
Collez la sortie complète si quelque chose cloche : elle suffit pour ajuster le code."""
import collections, io, re, zipfile
from run_pipeline import get_fs
from mtn.parse import parse_story

fs = get_fs(); B = "maqi-newswires"
live = sorted(fs.ls(f"{B}/live"))
print(f"live : {len(live)} fichiers ; premier {live[0].split('/')[-1]}, dernier {live[-1].split('/')[-1]}")
sample = live[:: max(1, len(live) // 300)][:300]
tags, st, types, isin_pref, tic_sfx, n_ticks, n_isin = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
times = []
for p, raw in fs.cat(sample).items():
    txt = raw.decode("utf-8", "replace")
    tags.update(set(re.findall(r"<([A-Za-z_][\w:.-]*)", txt)))
    r = parse_story(txt)
    if not r: continue
    st[r["story_type"]] += 1; types[r["technical"]] += 1; times.append(r["release_time"])
    n_ticks[len(r["tickers"])] += 1; n_isin[len(r["isins"])] += 1
    for i in r["isins"]: isin_pref[i[:2]] += 1
    for t in r["tickers"]: tic_sfx[t.rsplit(".", 1)[-1] if "." in t else "(aucun)"] += 1
print("balises (fichiers sur ~300) :", tags.most_common(30))
print("StoryType :", st.most_common(10), "| technique :", dict(types))
print("nb tickers/dépêche :", dict(n_ticks), "| nb ISIN/dépêche :", dict(n_isin))
print("préfixe pays des ISIN :", isin_pref.most_common(12))
print("suffixe des tickers :", tic_sfx.most_common(12))
print("période de l'échantillon live :", min(times), "->", max(times))
for z in sorted(p for p in fs.ls(f"{B}/archive") if p.endswith(".zip")):
    # structure constatée : archive.zip -> AAAA/MM/AAAAMMJJ.zip -> M<id>.xml (le zip externe ne contient que des zips journaliers)
    with fs.open(z, "rb") as f, zipfile.ZipFile(f) as zf:
        names = sorted(n for n in zf.namelist() if not n.endswith("/"))
        days = [n for n in names if n.lower().endswith(".zip")]
        print(f"{z.split('/')[-1]} : {len(names)} entrées dont {len(days)} zips journaliers ; "
              f"PÉRIODE {days[0].split('/')[-1][:8] if days else '?'} -> {days[-1].split('/')[-1][:8] if days else '?'}")
        fmt, tzs, has_isin, has_tic, nstory = collections.Counter(), collections.Counter(), 0, 0, 0
        for d in days[:: max(1, len(days) // 6)][:6]:
            with zipfile.ZipFile(io.BytesIO(zf.read(d))) as dz:
                xs = [n for n in dz.namelist() if n.lower().endswith(".xml")]
                for n in xs[:150]:
                    r = parse_story(dz.read(n), src="x", fname=n)
                    if r is None: continue
                    nstory += 1; fmt[r["fmt"]] += 1; tzs[r["tz"] or "(aucun)"] += 1
                    has_isin += bool(r["isins"]); has_tic += bool(r["tickers"])
        print(f"   échantillon {nstory} dépêches : formats {dict(fmt)} ; fuseaux de la ligne datée {dict(tzs)} ; "
              f"avec ISIN {has_isin} ; avec ticker {has_tic}")
print("\nbuckets visibles :")
for b in ["maqi-derived", "maqi-spglobal-clean", "maqi-sp-clean"]:
    try: print(" ", b, "->", [x.split("/")[-1] for x in fs.ls(b)][:25])
    except Exception as e: print(" ", b, "inaccessible :", type(e).__name__)
