"""Étape 1 : XML bruts (live/ + archives zip) -> corpus de dépêches dédupliqué.

Sortie : data/corpus/shard_*.parquet puis data/stories.parquet (une ligne par dépêche) et
data/diagnostics_stage1.json (ce qui a été lu, ignoré, en erreur : à relire avant de continuer).

Reprise : chaque shard terminé est écrit atomiquement ; relancer saute les shards existants.
"""
from __future__ import annotations

import io
import json
import time
import zipfile
from pathlib import Path

import pandas as pd

from .io_utils import exists_df, load_df, save_df
from .parse import FIELDS, parse_story


def _records_from_bytes(name: str, raw: bytes, src: str, stats: dict, depth: int = 0):
    low = name.lower()
    if low.endswith(".zip") and depth < 2:
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                for n in zf.namelist():
                    if n.endswith("/"):
                        continue
                    yield from _records_from_bytes(n, zf.read(n), src, stats, depth + 1)
        except zipfile.BadZipFile:
            stats["bad_zip"] = stats.get("bad_zip", 0) + 1
        return
    if low.endswith(".xml") or raw.lstrip()[:5] in (b"<?xml", b"<Docu"):
        rec = parse_story(raw, src=src, fname=name)
        if rec is None:
            stats["not_story"] = stats.get("not_story", 0) + 1
        else:
            stats["parsed"] = stats.get("parsed", 0) + 1
            yield rec
    else:
        ext = low.rsplit(".", 1)[-1] if "." in low else "(none)"
        stats[f"skipped_ext_{ext}"] = stats.get(f"skipped_ext_{ext}", 0) + 1


def _flush(recs: list[dict], out: Path, name: str):
    if not recs:
        return
    df = pd.DataFrame.from_records(recs, columns=FIELDS)
    df["topics"] = df["topics"].map(lambda x: " ".join(x))
    df["tickers"] = df["tickers"].map(lambda x: " ".join(x))
    df["isins"] = df["isins"].map(lambda x: " ".join(x))
    save_df(df, out / name)


def build_live(fs, bucket: str, out: Path, batch: int = 2000, limit: int | None = None, log=print) -> dict:
    """Lit live/*.xml par lots (fs.cat en parallèle)."""
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(fs.ls(f"{bucket}/live"))
    if limit:
        paths = paths[:limit]
    stats: dict = {"n_files": len(paths)}
    t0 = time.time()
    for k in range(0, len(paths), batch):
        shard = f"live_{k // batch:05d}"
        if exists_df(out / shard):
            continue
        chunk = paths[k:k + batch]
        try:
            blobs = fs.cat(chunk)  # dict path -> bytes
        except Exception as e:  # lot en échec : on retombe sur lecture fichier par fichier
            log(f"  lot {shard} : cat groupé échoué ({type(e).__name__}), lecture unitaire")
            blobs = {}
            for p in chunk:
                try:
                    blobs[p] = fs.cat_file(p)
                except Exception:
                    stats["read_error"] = stats.get("read_error", 0) + 1
        recs = []
        for p, raw in blobs.items():
            recs.extend(_records_from_bytes(p.split("/")[-1], raw, "live", stats))
        _flush(recs, out, shard)
        log(f"  {shard} : {len(recs)} dépêches ({k + len(chunk)}/{len(paths)} fichiers, {time.time() - t0:.0f}s)")
    return stats


def build_archives(fs, bucket: str, out: Path, flush_every: int = 20000, log=print) -> dict:
    """Parcourt archive/*.zip en flux (sans charger 2 Go en mémoire) ; lots de `flush_every` dépêches."""
    stats: dict = {}
    for zname in sorted(p for p in fs.ls(f"{bucket}/archive") if p.lower().endswith(".zip")):
        tag = zname.split("/")[-1].replace(".zip", "")
        recs, part = [], 0
        t0 = time.time()
        with fs.open(zname, "rb") as f, zipfile.ZipFile(f) as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
            stats[f"{tag}__entries"] = len(names)
            log(f"{tag} : {len(names)} entrées")
            for i, n in enumerate(names):
                shard = f"arc_{tag}_{part:05d}"
                if exists_df(out / shard):  # shard déjà écrit : on saute les entrées correspondantes
                    if (i + 1) % flush_every == 0:
                        part += 1
                    continue
                recs.extend(_records_from_bytes(n, zf.read(n), tag, stats))
                if len(recs) >= flush_every:
                    _flush(recs, out, shard)
                    log(f"  {shard} : {len(recs)} dépêches ({i + 1}/{len(names)}, {time.time() - t0:.0f}s)")
                    recs, part = [], part + 1
            _flush(recs, out, f"arc_{tag}_{part:05d}")
    return stats


def consolidate(out_dir: Path, final: Path, log=print) -> pd.DataFrame:
    """Concatène les shards, garde la dernière révision, retire retracts et dépêches techniques."""
    parts = sorted(out_dir.glob("*.parquet")) + sorted(out_dir.glob("*.pkl"))
    df = pd.concat([load_df(p) for p in parts], ignore_index=True)
    n0 = len(df)
    n_fmt = df["fmt"].value_counts().to_dict() if "fmt" in df else {}
    df["tid"] = df["tid"].fillna("").astype(str)
    df = df[df["tid"] != ""]  # sans identifiant (ni attribut ni nom de fichier) : inutilisable
    df = df.sort_values(["tid", "rev"]).drop_duplicates("tid", keep="last")
    n_dedup = len(df)
    df = df[~df["retract"]]
    n_noretract = len(df)
    df = df[~df["technical"]]
    df["release_time"] = pd.to_datetime(df["release_time"], format="%Y/%m/%d %H:%M:%S", errors="coerce")
    n_undated = int(df["release_time"].isna().sum())
    df = df.dropna(subset=["release_time", "headline"])
    # recouvrement possible live/archive : identifiants différents (G... / M...), on compare minute + titre + tickers ;
    # on garde en dernier le format « live » (il porte l'ISIN)
    df["_min"] = df["release_time"].dt.floor("min")
    df = df.sort_values(["fmt", "release_time"]).drop_duplicates(["_min", "headline", "tickers"], keep="last").drop(columns="_min")
    df = df.sort_values("release_time").reset_index(drop=True)
    log(f"formats lus : {n_fmt} ; sans heure exploitable (retirées) : {n_undated}")
    log(f"consolidation : {n0} -> {n_dedup} (révisions) -> {n_noretract} (sans retract) -> {len(df)} (non techniques, datées)")
    save_df(df, final)
    return df


def run(fs, bucket: str, data_dir: str | Path, live_limit: int | None = None, archives: bool = True, log=print):
    data_dir = Path(data_dir)
    out = data_dir / "corpus"
    stats = {"live": build_live(fs, bucket, out, limit=live_limit, log=log)}
    if archives:
        stats["archives"] = build_archives(fs, bucket, out, log=log)
    df = consolidate(out, data_dir / "stories", log=log)
    stats["final"] = dict(
        n=len(df), t_min=str(df.release_time.min()), t_max=str(df.release_time.max()),
        story_types=df.story_type.value_counts().head(10).to_dict(),
        with_isin=int((df.isins != "").sum()), with_ticker=int((df.tickers != "").sum()),
    )
    (data_dir / "diagnostics_stage1.json").write_text(json.dumps(stats, indent=2, default=str))
    log(json.dumps(stats["final"], indent=2, default=str))
    return df
