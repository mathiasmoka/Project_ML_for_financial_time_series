"""MT Newswires loaders.

Two sources are stitched into one story table:

* the raw North-America archive ``maqi-newswires/archive/noam-archive.zip`` (one zip of daily zips
  of XML documents, 2016-01-01 -> 2026-07-10). Each XML carries ReleaseTime (New York local time,
  no offset), TransmissionID, RevisionID, Retract, StoryType, TechnicalStory, Metadata (topic codes),
  Headline, Body and Tickers, but no ISIN;
* the clean Parquet delivery ``newswires/stories`` + ``newswires/story_tickers`` read with
  ``maqi_data`` (2026-07-07 -> 2026-11-20), where release_time is already in UTC.

Both use the same vendor identifiers (checked: 100 % of the 2026-07-08 archive IDs are in the clean
delivery), so the overlap (7-10 July 2026) is removed on (transmission_id, revision_id), keeping
the clean copy.

Output schema (one row per story revision), see STORY_COLUMNS. Everything is cached as Parquet in
``config.cache_dir("news")`` on the platform; the cache never leaves the working environment.
"""
from __future__ import annotations

import html
import io
import json
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from . import config as C

STORY_COLUMNS = [
    "transmission_id", "revision_id", "release_time", "retract", "story_type", "technical_story",
    "headline", "body_lead", "body_words", "topics", "tickers", "source",
]

_WS = re.compile(r"\s+")
_DATELINE = re.compile(
    r"^\s*\d{1,2}:\d{2}\s*[AP]M\s+[A-Z]{2,4},\s*\d{2}/\d{2}/\d{4}\s*\(MT Newswires\)\s*--\s*")
_DAY_ZIP = re.compile(r"(\d{8})\.zip$")


def _clean(s: str | None) -> str:
    return _WS.sub(" ", html.unescape(s or "")).strip()


def _text(el) -> str:
    return _clean("".join(el.itertext())) if el is not None else ""


def parse_document(raw: bytes | str) -> dict | None:
    """One MT Newswires XML document -> flat dict (release time still New York local, as a string)."""
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return None
    if root.tag != "Document":
        return None
    body_el = root.find("Body")
    body = ""
    if body_el is not None:
        paras = [_text(p) for p in body_el.iter("p")]
        body = " ".join(p for p in paras if p) or _text(body_el)
    body = _DATELINE.sub("", body)  # "03:45 PM EDT, 07/07/2026 (MT Newswires) -- "
    return dict(
        transmission_id=root.get("TransmissionID"),
        revision_id=str(root.get("RevisionID") or "0"),
        release_ny=root.get("ReleaseTime"),
        retract=(root.get("Retract") or "FALSE").upper() == "TRUE",
        story_type=_text(root.find("StoryType")),
        technical_story=_text(root.find("TechnicalStory")).upper() == "TRUE",
        headline=_text(root.find("Headline")),
        body_lead=body[: C.BODY_LEAD_CHARS],
        body_words=len(body.split()),
        topics=" ".join((root.findtext("Metadata") or "").split()),
        tickers=" ".join((root.findtext("Tickers") or "").split()),
    )


def ny_to_utc(s: pd.Series) -> pd.Series:
    """'YYYY/MM/DD HH:MM:SS' New York local time -> UTC timestamps.

    Same convention as the MaQI converter: in the repeated hour of the November clock change the
    later instant (standard time) is used; times in the skipped March hour are shifted forward."""
    t = pd.to_datetime(s, format="%Y/%m/%d %H:%M:%S", errors="coerce")
    t = t.dt.tz_localize(C.NY_TZ, ambiguous=np.zeros(len(t), dtype=bool), nonexistent="shift_forward")
    return t.dt.tz_convert("UTC")


# --- Raw archive ---------------------------------------------------------------------------------
def _open_archive(fs):
    f = fs.open(C.ARCHIVE_PATH, "rb")
    outer = zipfile.ZipFile(f)
    index = {}
    for name in outer.namelist():
        m = _DAY_ZIP.search(name)
        if m:
            index[m.group(1)] = name
    return f, outer, index


def _read_day(outer: zipfile.ZipFile, name: str) -> tuple[list[dict], int]:
    rows, bad = [], 0
    with zipfile.ZipFile(io.BytesIO(outer.read(name))) as z:
        for x in z.namelist():
            if not x.lower().endswith(".xml"):
                continue
            r = parse_document(z.read(x))
            if r is None:
                bad += 1
            else:
                rows.append(r)
    return rows, bad


def _finish_archive_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=STORY_COLUMNS)
    df["release_time"] = ny_to_utc(df.pop("release_ny"))
    df["source"] = "archive"
    df["body_words"] = df["body_words"].astype("int32")
    return df[STORY_COLUMNS]


def build_archive(fs=None, years: Iterable[int] | None = None, refresh: bool = False,
                  log: Callable = print) -> pd.DataFrame:
    """Parse the raw archive year by year, caching one Parquet file per year (resumable)."""
    if fs is None:
        import maqi_data as maqi
        fs = maqi.filesystem()
    out_dir = C.cache_dir("news")
    first, last = int(C.ARCHIVE_FIRST_DAY[:4]), int(C.ARCHIVE_LAST_DAY[:4])
    years = list(years) if years is not None else list(range(first, last + 1))
    todo = [y for y in years if refresh or not (out_dir / f"archive_{y}.parquet").exists()]
    if todo:
        f, outer, index = _open_archive(fs)
        try:
            for y in todo:
                t0, rows, bad = time.time(), [], 0
                day_names = [index[d] for d in sorted(index) if d.startswith(str(y))]
                for name in day_names:
                    r, b = _read_day(outer, name)
                    rows.extend(r)
                    bad += b
                df = _finish_archive_frame(rows)
                df.to_parquet(out_dir / f"archive_{y}.parquet", index=False)
                log(f"  archive {y}: {len(day_names)} daily zips, {len(df):,} documents, "
                    f"{bad} unparseable, {time.time() - t0:.0f}s")
        finally:
            outer.close()
            f.close()
    frames = [pd.read_parquet(out_dir / f"archive_{y}.parquet") for y in years]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=STORY_COLUMNS)


# --- Clean delivery ------------------------------------------------------------------------------
def _topics_from_metadata(s: str | None) -> str:
    """The clean delivery keeps vendor <Metadata> codes inside a JSON string:
    ``{"metadata": {"tag": "Metadata", "text": "BOND.MN\\nFORE.MN ..."}, "unknown": [...], ...}``."""
    if not s:
        return ""
    try:
        d = json.loads(s)
    except (TypeError, ValueError):
        return ""
    v = d.get("metadata") if isinstance(d, dict) else None
    if isinstance(v, dict):
        v = v.get("text")
    return " ".join(v.split()) if isinstance(v, str) else ""


def load_live(delivery: str = C.LIVE_DELIVERY, refresh: bool = False, log: Callable = print) -> pd.DataFrame:
    """Clean MT Newswires delivery (stories + ticker links) in the archive schema."""
    path = C.cache_dir("news") / f"live_{delivery}.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    import maqi_data as maqi
    t0 = time.time()
    st = maqi.read("newswires/stories", delivery=delivery, known_at="latest", limit=None,
                   columns=["transmission_id", "revision_id", "release_time", "retract", "story_type",
                            "technical_story", "headline", "body", "metadata"])
    tk = maqi.read("newswires/story_tickers", delivery=delivery, limit=None,
                   columns=["transmission_id", "revision_id", "ticker"])
    tick = (tk.dropna(subset=["ticker"]).groupby(["transmission_id", "revision_id"], sort=False)["ticker"]
            .agg(" ".join).rename("tickers").reset_index())
    body = st["body"].fillna("").map(lambda b: _DATELINE.sub("", _clean(b)))
    df = st.drop(columns=["body", "metadata"]).assign(
        body_lead=body.str.slice(0, C.BODY_LEAD_CHARS),
        body_words=body.str.split().str.len().fillna(0).astype("int32"),
        topics=st["metadata"].map(_topics_from_metadata),
        headline=st["headline"].fillna("").map(_clean),
        source="live",
    ).merge(tick, on=["transmission_id", "revision_id"], how="left")
    df["tickers"] = df["tickers"].fillna("")
    df["release_time"] = pd.to_datetime(df["release_time"], utc=True)
    df["revision_id"] = df["revision_id"].astype(str)
    df = df[STORY_COLUMNS]
    df.to_parquet(path, index=False)
    log(f"  live delivery {delivery}: {len(df):,} story revisions, {time.time() - t0:.0f}s")
    return df


# --- Combined story table ------------------------------------------------------------------------
def load_stories(fs=None, refresh: bool = False, log: Callable = print) -> pd.DataFrame:
    """All story revisions 2016-01-01 -> 2026-11-20 (archive + clean delivery, overlap removed)."""
    path = C.cache_dir("news") / "stories_all.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    live = load_live(refresh=refresh, log=log)
    arch = build_archive(fs, refresh=refresh, log=log)
    df = pd.concat([live, arch], ignore_index=True)
    n0 = len(df)
    df = df.dropna(subset=["transmission_id", "release_time"])
    df = df.drop_duplicates(["transmission_id", "revision_id"], keep="first")  # live listed first
    df = df.sort_values("release_time", kind="stable").reset_index(drop=True)
    log(f"  stories: {n0:,} rows -> {len(df):,} after dropping undated rows and the archive/live overlap")
    df.to_parquet(path, index=False)
    return df


def first_publications(stories: pd.DataFrame) -> pd.DataFrame:
    """One row per story: drop retracted transmissions, keep the first revision of each.

    Using the first revision's time and text avoids look-ahead from later corrections."""
    retracted = stories.loc[stories["retract"], "transmission_id"].unique()
    s = stories[~stories["transmission_id"].isin(retracted)]
    rev = pd.to_numeric(s["revision_id"], errors="coerce").fillna(0)
    s = s.assign(_rev=rev).sort_values(["transmission_id", "_rev"]).drop_duplicates("transmission_id")
    return s.drop(columns="_rev").sort_values("release_time", kind="stable").reset_index(drop=True)


_US_CLASS_SUFFIX = {"A", "B", "C"}


def is_us_ticker(t: pd.Series) -> pd.Series:
    """US listings carry no exchange suffix in MT Newswires (``AAPL``); share classes keep a
    one-letter class suffix (``BRK.B``). Foreign listings carry a venue suffix (``DBK.F``, ``RY.TO``)."""
    base_ok = t.str.match(r"^[A-Z][A-Z0-9]{0,5}(\.[A-Z])?$")
    suffix = t.str.extract(r"\.([A-Z]+)$")[0]
    return base_ok & (suffix.isna() | suffix.isin(_US_CLASS_SUFFIX))


def story_ticker_links(stories: pd.DataFrame) -> pd.DataFrame:
    """Long table (one row per story x ticker) with the number of tickers on the story."""
    s = stories[["transmission_id", "release_time", "tickers"]].copy()
    s["ticker"] = s["tickers"].str.split()
    s["n_tickers"] = s["ticker"].str.len().fillna(0).astype("int16")
    links = s.drop(columns="tickers").explode("ticker").dropna(subset=["ticker"])
    links = links.drop_duplicates(["transmission_id", "ticker"])
    links["is_us"] = is_us_ticker(links["ticker"])
    return links.reset_index(drop=True)
