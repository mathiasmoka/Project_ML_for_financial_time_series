"""Jeu de données SIMULÉ pour vérifier la plomberie de bout en bout (pas de résultat scientifique).
Effets plantés : l'intensité de news augmente le volume du lendemain ; la nouveauté amplifie |AR| ;
les relèvements d'analystes donnent +60 pb sur [0,+1], les abaissements -60 pb (surtout si nouveaux)."""
from __future__ import annotations
import io, os, zipfile, random
from pathlib import Path
import numpy as np
import pandas as pd

TEMPLATES = [
    "{b} Raises Price Target on {c} to ${x} From ${y}", "{b} Cuts Price Target on {c} to ${x} From ${y}",
    "{b} Upgrades {c} to Buy From Neutral", "{b} Downgrades {c} to Sell From Hold",
    "{c} Q{q} EPS ${x} Beats Estimates", "{c} Announces Share Buyback of ${x} Million",
    "{c} Shares Rise on Strong Demand", "{c} Names New Chief Financial Officer",
]
BROKERS = ["Goldman", "Morgan Stanley", "Citi", "BofA", "Jefferies", "Barclays"]


def xml_story(tid, rt, headline, body, isin, tic):
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<Document ReleaseTime="{rt:%Y/%m/%d %H:%M:%S}" TransmissionID="G{tid}" RevisionID="0" Retract="FALSE">
<StoryType>Regular-Session</StoryType>
<TechnicalStory>FALSE</TechnicalStory>
<Metadata>
STOK.MN
FINL.MN
</Metadata>
<Headline>{headline}</Headline>
<Body>
<p>{rt:%I:%M %p} EDT, {rt:%m/%d/%Y} (MT Newswires) -- {body}</p>
</Body>
<Tickers>{tic}</Tickers>
<ISIN>{isin}</ISIN>
<Copyright>x</Copyright>
</Document>'''


def make(root: Path, n_firms=120, n_days=420, seed=0):
    rng = np.random.default_rng(seed); random.seed(seed)
    days = pd.bdate_range("2024-01-02", periods=n_days)
    firms = []
    for i in range(n_firms):
        cus = f"{100000000 + i * 37:09d}"[:9]
        firms.append(dict(i=i, name=f"Firm{i:03d} Corp", tic=f"F{i:03d}", cusip9=cus, isin="US" + cus + "0",
                          key=f"{1000 + i}-01", size=rng.uniform(0, 2)))
    # news
    stories, tid = [], 2_000_000
    for f in firms:
        rate = rng.uniform(0.03, 0.35)
        for d in days:
            n = rng.poisson(rate * (3 if rng.random() < 0.02 else 1))
            for _ in range(n):
                tid += 1
                tm = rng.choice(len(TEMPLATES), p=[.1, .1, .06, .06, .14, .08, .26, .2])
                rt = d + pd.Timedelta(hours=float(rng.uniform(6, 20)))
                yo = int(rng.integers(10, 90)); u = float(rng.uniform(0.02, 0.30)); rev = None
                if tm == 0: xn = round(yo * (1 + u), 2); rev = xn / yo - 1
                elif tm == 1: xn = round(yo * (1 - u), 2); rev = xn / yo - 1
                else: xn = int(rng.integers(5, 90))
                h = TEMPLATES[tm].format(b=random.choice(BROKERS), c=f["name"], x=xn, y=yo, q=int(rng.integers(1, 5)))
                body = f"{f['name']} ({f['tic']}) update number {int(rng.integers(0, 10**6))}. " + " ".join(
                    random.choices(["growth", "margin", "cost", "demand", "supply", "guidance", "outlook", "capital",
                                    "dividend", "regulation", "contract", "cloud", "energy", "retail"], k=25))
                stories.append(dict(tid=tid, rt=rt, h=h, body=body, f=f, tm=tm, rev=rev))
    # quasi-doublons (nouveauté faible) : 25 % des dépêches reprennent un titre/corps récent du même émetteur
    stories.sort(key=lambda s: s["rt"])
    last = {}
    for s in stories:
        k = s["f"]["i"]
        if k in last and (s["rt"] - last[k]["rt"]).days <= 20 and rng.random() < 0.25:
            s["body"] = last[k]["body"]; s["h"] = last[k]["h"]; s["dup"] = True
        last[k] = s
    # prix
    idx_ret = rng.normal(0, 0.008, n_days)
    didx = {d: j for j, d in enumerate(days)}
    R = np.zeros((n_firms, n_days)); V = np.zeros((n_firms, n_days))
    for f in firms:
        R[f["i"]] = idx_ret + rng.normal(0, 0.012, n_days)
        V[f["i"]] = 12 + f["size"] + rng.normal(0, 0.3, n_days)
    for s in stories:
        close_after = s["rt"].hour >= 16
        d0 = s["rt"].normalize() + pd.Timedelta(days=1 if close_after else 0)
        j = days.searchsorted(d0)
        if j >= n_days - 2: continue
        i = s["f"]["i"]
        nov = 0.2 if s.get("dup") else 1.0
        sh = rng.normal(0, 0.01 * (0.5 + nov))  # |AR| plus grand si nouveau
        R[i, j] += sh
        if s["tm"] in (0, 1): R[i, j:j + 2] += 0.03 * s["rev"] * nov  # effet proportionnel à l'ampleur, x nouveauté
        if s["tm"] == 2: R[i, j:j + 2] += 0.003 * nov
        if s["tm"] == 3: R[i, j:j + 2] -= 0.003 * nov
        V[i, j + 1] += 0.25  # attention : volume du lendemain
    rows = []
    for f in firms:
        px = 40 * np.exp(np.cumsum(R[f["i"]]))
        for j, d in enumerate(days):
            rows.append((f["key"], f["isin"], f["cusip9"], d, R[f["i"], j], px[j], np.exp(V[f["i"], j])))
    prices = pd.DataFrame(rows, columns=["key", "isin", "cusip9", "date", "ret", "prc", "vol"])
    # fichiers XML + archive
    live = root / "mtn-bucket" / "live"; arc = root / "mtn-bucket" / "archive"
    live.mkdir(parents=True, exist_ok=True); arc.mkdir(parents=True, exist_ok=True)
    half = len(stories) // 2
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for s in stories[:half]:
            zf.writestr(f"G{s['tid']}_0.xml", xml_story(s["tid"], s["rt"], s["h"], s["body"], s["f"]["isin"], s["f"]["tic"]))
        zf.writestr("readme.txt", "x")
    (arc / "noam-archive.zip").write_bytes(buf.getvalue())
    for s in stories[half:]:
        (live / f"G{s['tid']}_0.xml").write_text(xml_story(s["tid"], s["rt"], s["h"], s["body"], s["f"]["isin"], s["f"]["tic"]))
    # une dépêche retractée, une technique, une révision
    s = stories[half + 1]
    (live / "G9000001_0.xml").write_text(xml_story(9000001, s["rt"], "RETRACTED", "x", s["f"]["isin"], s["f"]["tic"]).replace('Retract="FALSE"', 'Retract="TRUE"'))
    return prices, len(stories)


class LocalFS:
    """Imite l'API s3fs utilisée par l'étape 1 (ls, cat, cat_file, open)."""
    def __init__(self, base: Path): self.base = Path(base)
    def _p(self, p): return self.base / p
    def ls(self, p): return sorted(str(Path(p) / q.name) for q in self._p(p).iterdir())
    def cat_file(self, p): return self._p(p).read_bytes()
    def cat(self, ps): return {p: self.cat_file(p) for p in ps}
    def open(self, p, mode="rb"): return open(self._p(p), mode)
