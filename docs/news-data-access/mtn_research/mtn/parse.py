"""Parsing des dépêches MT Newswires (XML) en enregistrements plats.

Format observé (extrait réel) :
<Document ReleaseTime="2026/07/07 15:45:11" TransmissionID="G2665932" RevisionID="0" Retract="FALSE">
  <StoryType>Regular-Session</StoryType>
  <TechnicalStory>FALSE</TechnicalStory>
  <Metadata>STOK.MN FINL.MN ...</Metadata>     (codes thématiques, un par ligne)
  <Headline>...</Headline>
  <Body><p>03:45 PM EDT, 07/07/2026 (MT Newswires) -- ...</p>...</Body>
  <Tickers>DBK.F</Tickers>
  <ISIN>DE0005140008</ISIN>
  <Copyright>...</Copyright>
</Document>
"""
from __future__ import annotations

import html
import numpy as np
import re
import xml.etree.ElementTree as ET
from typing import Optional

FIELDS = [
    "tid", "rev", "release_time", "retract", "story_type", "technical",
    "topics", "headline", "body", "tickers", "isins", "src", "fmt", "tz",
]

_P_RE = re.compile(r"<p>(.*?)</p>", re.S | re.I)
_TAG_RE = re.compile(r"<[^>]+>")
_DATELINE_RE = re.compile(r"^\s*\d{1,2}:\d{2}\s*[AP]M\s+[A-Z]{2,4},\s*\d{2}/\d{2}/\d{4}\s*\(MT Newswires\)\s*--\s*")
_DATELINE_PARSE = re.compile(
    r"^\s*(\d{1,2}):(\d{2})\s*([AP]M)\s+([A-Z]{2,4}),\s*(\d{2})/(\d{2})/(\d{4})\s*\(MT Newswires\)", re.I)
_SPLIT_RE = re.compile(r"[,;\s]+")
ET_TZ = {"EST", "EDT"}  # fuseaux acceptés pour reconstruire une heure de New York


def dateline_time(body: str):
    """Lit « 04:15 AM EST, 02/02/2026 (MT Newswires) -- » : renvoie (« AAAA/MM/JJ HH:MM:00 », fuseau) ou (None, None).
    Les archives n'ont PAS l'attribut ReleaseTime : cette ligne est alors la seule horloge de la dépêche."""
    m = _DATELINE_PARSE.match(body or "")
    if not m:
        return None, None
    hh, mm, ap, tz, mo, dd, yy = m.groups()
    h = int(hh) % 12 + (12 if ap.upper() == "PM" else 0)
    if not (0 <= int(mo) <= 99 and 1 <= int(mo) <= 12 and 1 <= int(dd) <= 31):
        return None, tz.upper()
    return f"{yy}/{mo}/{dd} {h:02d}:{mm}:00", tz.upper()


def _clean(txt: Optional[str]) -> str:
    if not txt:
        return ""
    return re.sub(r"\s+", " ", html.unescape(txt)).strip()


def _split(txt: Optional[str]) -> list[str]:
    if not txt:
        return []
    return [t for t in _SPLIT_RE.split(txt.strip()) if t]


def _regex_fallback(raw: str) -> Optional[dict]:
    """Repli tolérant si le XML est mal formé."""
    def grab(tag):
        m = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", raw, re.S | re.I)
        return m.group(1) if m else ""
    m = re.search(r"<Document\b([^>]*)>", raw)
    if not m:
        return None
    attrs = dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))
    paras = [_clean(_TAG_RE.sub("", p)) for p in _P_RE.findall(grab("Body"))]
    return dict(
        tid=attrs.get("TransmissionID"), rev=int(attrs.get("RevisionID", 0) or 0),
        release_time=attrs.get("ReleaseTime"), retract=attrs.get("Retract", "FALSE").upper() == "TRUE",
        story_type=_clean(grab("StoryType")), technical=_clean(grab("TechnicalStory")).upper() == "TRUE",
        topics=_split(grab("Metadata")), headline=_clean(_TAG_RE.sub("", grab("Headline"))),
        body=" ".join(paras), tickers=_split(grab("Tickers")), isins=_split(grab("ISIN")), src="",
    )


def parse_story(raw: bytes | str, src: str = "", fname: str = "") -> Optional[dict]:
    """Retourne un dict plat, ou None si le document n'est pas une dépêche.

    Deux formats coexistent (constat sur le notebook d'exemple) :
      live/    <Document ReleaseTime=.. TransmissionID=.. RevisionID=.. Retract=..> + <ISIN>   (fichiers G<id>_0.xml)
      archive/ <Document> SANS attribut, SANS <ISIN>, fichiers M<id>.xml : l'heure est dans la ligne datée du corps,
               l'identifiant est le nom du fichier, l'émetteur ne se lit que dans <Tickers>.
    """
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    try:
        root = ET.fromstring(raw.encode("utf-8"))
        if root.tag != "Document":
            return None
        g = lambda tag: (root.findtext(tag) or "")
        body_el = root.find("Body")
        if body_el is not None:
            paras = [_clean("".join(p.itertext())) for p in body_el.iter("p")]
            body = " ".join(p for p in paras if p) or _clean("".join(body_el.itertext()))
        else:
            body = ""
        rec = dict(
            tid=root.get("TransmissionID"), rev=int(root.get("RevisionID", 0) or 0),
            release_time=root.get("ReleaseTime"), retract=(root.get("Retract", "FALSE").upper() == "TRUE"),
            story_type=_clean(g("StoryType")), technical=_clean(g("TechnicalStory")).upper() == "TRUE",
            topics=_split(g("Metadata")), headline=_clean(g("Headline")), body=body,
            tickers=_split(g("Tickers")), isins=_split(g("ISIN")), src="",
        )
    except ET.ParseError:
        rec = _regex_fallback(raw)
        if rec is None:
            return None
    rec["fmt"] = "live" if rec.get("release_time") else "archive"
    ts, tz = dateline_time(rec["body"])
    rec["tz"] = tz or ""
    if not rec.get("release_time"):
        rec["release_time"] = ts if tz in ET_TZ else None  # fuseau inconnu : on n'invente pas d'heure
    if not rec.get("tid"):
        stem = re.sub(r"\.xml$", "", (fname or "").replace("\\", "/").rsplit("/", 1)[-1], flags=re.I)
        rec["tid"] = f"{src}:{stem}" if stem else None
    rec["body"] = _DATELINE_RE.sub("", rec["body"])
    rec["src"] = src
    return rec


# --- Règles de classification des titres (transparentes, auditables) --------------------
_PT_UP = re.compile(r"price (objective|target) (up|raised|boosted|lifted|increased|hiked)|raises? (the )?(price )?(objective|target)|(pt|price target) (up|raised)", re.I)
_PT_DN = re.compile(r"price (objective|target) (down|cut|lowered|slashed|reduced|trimmed)|(cuts?|lowers?|trims?|slashes?) (the )?(price )?(objective|target)|(pt|price target) (down|cut|lowered)", re.I)
_UPGRADE = re.compile(r"\bupgrade[sd]?\b|raised to (buy|outperform|overweight)|\bto (buy|outperform|overweight) from\b", re.I)
_DOWNGRADE = re.compile(r"\bdowngrade[sd]?\b|cut to (sell|underperform|underweight|hold|neutral)|\bto (sell|underperform|underweight|neutral|hold) from\b", re.I)
_INITIATE = re.compile(r"\b(initiate[sd]?|initiating|starts?|launch(es|ed)?) (coverage|with)\b|\binitiat(es|ed|ion) (coverage)?", re.I)
_EARNINGS = re.compile(r"\b(earnings|eps|q[1-4]\b|quarterly|guidance|outlook)\b", re.I)
_MA = re.compile(r"\b(to acquire|acquisition|merger|takeover|buyout|to be acquired|buy ?out|offer to)\b", re.I)


def classify_headline(headline: str) -> dict:
    """Drapeaux binaires sur le titre. Pas de modèle : des motifs lisibles."""
    h = headline or ""
    d = dict(
        pt_up=bool(_PT_UP.search(h)), pt_down=bool(_PT_DN.search(h)),
        upgrade=bool(_UPGRADE.search(h)), downgrade=bool(_DOWNGRADE.search(h)),
        initiate=bool(_INITIATE.search(h)), earnings=bool(_EARNINGS.search(h)), ma=bool(_MA.search(h)),
    )
    # un titre à la fois « upgrade » et « downgrade » est ambigu : on neutralise
    if d["upgrade"] and d["downgrade"]:
        d["upgrade"] = d["downgrade"] = False
    if d["pt_up"] and d["pt_down"]:
        d["pt_up"] = d["pt_down"] = False
    d["analyst_pos"] = d["pt_up"] or d["upgrade"]
    d["analyst_neg"] = d["pt_down"] or d["downgrade"]
    d["analyst_any"] = d["analyst_pos"] or d["analyst_neg"] or d["initiate"]
    return d


# --- Révisions d'objectif de cours : ancien et nouveau niveau, courtier --------------------------------------
_NUM = r"([0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)?)"
_CUR = r"(?:US|CA|C|A|AU|HK|NZ)?\s?[$€£¥]?\s?"
_WORD_CUR = r"(?:\s?(?:euros?|dollars?|pounds?|francs?|yen|cents|pence|[A-Z]{3}))?"
_PT_SENT = re.compile(r"(price\s+(?:target|objective)|\bPTs?\b|\bPOs?\b|target\s+price)", re.I)
_TO_FROM = re.compile(rf"\bto\s+{_CUR}{_NUM}{_WORD_CUR}[^.;]{{0,40}}?\bfrom\s+{_CUR}{_NUM}", re.I)
_FROM_TO = re.compile(rf"\bfrom\s+{_CUR}{_NUM}{_WORD_CUR}[^.;]{{0,40}}?\bto\s+{_CUR}{_NUM}", re.I)
_BROKER = re.compile(
    r"^(?P<b>[A-Z][\w&.\-' ]{1,40}?)\s+(?:Raises|Cuts|Lowers|Lifts|Boosts|Hikes|Trims|Upgrades|Downgrades|Sets|Initiates|"
    r"Maintains|Reiterates|Bumps|Increases|Slashes|Reduces|Adjusts|Updates|Reaffirms|Resumes)\b")


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def extract_pt_revision(headline: str, body: str = "") -> dict:
    """Ancien (pt_old) et nouveau (pt_new) objectif de cours, ampleur relative pt_rev = new/old - 1.

    On cherche d'abord dans le titre, puis dans les phrases du corps qui parlent d'objectif de cours.
    Garde-fous : niveaux > 0 et rapport new/old dans [0.2 ; 5] (sinon : erreur de lecture probable).
    Le courtier n'est lu que dans le titre (« <Courtier> Raises ... »)."""
    out = dict(pt_new=np.nan, pt_old=np.nan, pt_rev=np.nan, pt_src="", broker="")
    h = headline or ""
    m = _BROKER.match(h)
    if m:
        out["broker"] = re.sub(r"\s+", " ", m.group("b")).strip().lower()
    cands = []
    if _PT_SENT.search(h):
        cands.append(("headline", h))
    for s in re.split(r"(?<=[.!?])\s+", body or ""):
        if _PT_SENT.search(s):
            cands.append(("body", s))
    for src, text in cands:
        mt = _TO_FROM.search(text)
        if mt:
            new, old = _num(mt.group(1)), _num(mt.group(2))
        else:
            mf = _FROM_TO.search(text)
            if not mf:
                continue
            old, new = _num(mf.group(1)), _num(mf.group(2))
        if old > 0 and new > 0 and 0.2 <= new / old <= 5:
            out.update(pt_new=new, pt_old=old, pt_rev=new / old - 1.0, pt_src=src)
            break
    return out
