"""Étape 2 : caractéristiques de texte, par (dépêche, émetteur).

- explosion par ISIN (un émetteur = une ligne) ; on ne garde que les dépêches ciblées (<= max_entities ISIN),
  sinon la dépêche parle d'un secteur et non d'un titre ;
- drapeaux de titre (analystes, résultats, M&A) par motifs lisibles ;
- NOUVEAUTÉ : 1 - similarité cosinus maximale (TF-IDF titre + début du corps) avec les dépêches du même
  émetteur sur les `window_days` jours précédents. 1 = rien de comparable récemment ; 0 = quasi-doublon.
Aucune donnée de prix n'est utilisée ici : l'étape est donc rejouable avant d'avoir branché Compustat.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .io_utils import save_df
from .parse import classify_headline, extract_pt_revision


_PLAIN_TICKER = r"^[A-Z]{1,5}$"  # symbole américain simple : ni suffixe de place (.F, .TO), ni chiffre (futures CLX1)


def attach_isin_from_tickers(stories: pd.DataFrame, min_share: float = 0.8, log=print) -> pd.DataFrame:
    """Les ARCHIVES n'ont pas de balise <ISIN> : l'émetteur ne se lit que dans <Tickers>.
    On apprend ticker -> ISIN sur les dépêches LIVE qui portent les deux (un seul ticker et un seul ISIN), puis on
    l'applique aux dépêches sans ISIN à ticker unique. Limites (à écrire dans le papier) :
      - un ticker absent du live n'est pas résolu (société disparue avant la période live : biais de survie) ;
      - un ticker réattribué à une autre société peut être mal résolu (on exige >= min_share d'un même ISIN)."""
    df = stories.copy()
    tk = df.tickers.str.split(" ")
    isn = df.isins.str.split(" ")
    both = (df.isins != "") & (df.tickers != "") & (tk.map(len) == 1) & (isn.map(len) == 1)
    ref = pd.DataFrame({"tic": tk[both].str[0], "isin": isn[both].str[0]})
    ref = ref[ref.tic.str.match(_PLAIN_TICKER)]
    share = ref.groupby("tic").isin.agg(lambda s: s.value_counts(normalize=True).iloc[0])
    top = ref.groupby("tic").isin.agg(lambda s: s.value_counts().index[0])
    mp = top[share[share >= min_share].index]
    need = (df.isins == "") & (df.tickers != "") & (tk.map(len) == 1)
    cand = need & tk.str[0].str.match(_PLAIN_TICKER)
    resolved = cand & tk.str[0].isin(mp.index)
    df.loc[resolved, "isins"] = tk[resolved].str[0].map(mp)
    log(f"stage2 : table ticker -> ISIN apprise sur {int(both.sum()):,} dépêches live ({len(mp):,} tickers) ; "
        f"{int(resolved.sum()):,}/{int(cand.sum()):,} dépêches sans ISIN à ticker simple résolues "
        f"({int(resolved.sum()) / max(int(cand.sum()), 1):.0%}) ; {int((need & ~cand).sum()):,} à ticker non simple laissées de côté")
    return df


def explode_entities(stories: pd.DataFrame, countries=("US", "CA"), max_entities: int = 3) -> pd.DataFrame:
    df = stories[stories.isins != ""].copy()
    df["isin_list"] = df.isins.str.split(" ")
    df["n_ent"] = df.isin_list.map(len)
    df = df[df.n_ent <= max_entities]
    df = df.explode("isin_list").rename(columns={"isin_list": "isin_code"})
    df = df[df["isin_code"].str.len() == 12]
    if countries:
        df = df[df["isin_code"].str[:2].isin(countries)]
    df["cusip9"] = df["isin_code"].str[2:11]  # US/CA : le CUSIP est inclus dans l'ISIN
    return df.reset_index(drop=True)


def novelty_scores(df: pd.DataFrame, window_days: int = 30, max_features: int = 200_000, chunk: int = 1500) -> pd.DataFrame:
    """Ajoute `novelty`, `max_sim`, `n_prior` (nb de dépêches du même émetteur dans la fenêtre)."""
    text = (df.headline + ". " + df.body.str.slice(0, 800)).values
    vec = TfidfVectorizer(max_features=max_features, sublinear_tf=True, min_df=3, ngram_range=(1, 2),
                          stop_words="english", dtype=np.float32)
    X = vec.fit_transform(text)  # lignes L2-normalisées -> produit scalaire = cosinus
    t = df.release_time.values.astype("datetime64[s]").astype(np.int64)
    win = window_days * 86400
    max_sim = np.zeros(len(df), dtype=np.float32)
    n_prior = np.zeros(len(df), dtype=np.int32)
    for _, idx in df.groupby("isin_code", sort=False).indices.items():
        idx = idx[np.argsort(t[idx], kind="stable")]
        if len(idx) == 1:
            continue
        tg, Xg = t[idx], X[idx]
        for a in range(0, len(idx), chunk):
            b = min(a + chunk, len(idx))
            S = (Xg[a:b] @ Xg.T).toarray()  # (b-a) x m
            rows = np.arange(a, b)[:, None]
            cols = np.arange(len(idx))[None, :]
            dt = tg[a:b, None] - tg[None, :]
            mask = (cols < rows) & (dt >= 0) & (dt <= win)  # dépêches antérieures dans la fenêtre
            S = np.where(mask, S, 0.0)
            max_sim[idx[a:b]] = S.max(axis=1)
            n_prior[idx[a:b]] = mask.sum(axis=1)
    out = df.copy()
    out["max_sim"] = max_sim
    out["n_prior"] = n_prior
    out["novelty"] = np.where(n_prior == 0, 1.0, 1.0 - max_sim)
    return out


def build_features(stories: pd.DataFrame, out_path, window_days: int = 30, countries=("US", "CA"),
                   max_entities: int = 3, log=print) -> pd.DataFrame:
    stories = attach_isin_from_tickers(stories, log=log)
    df = explode_entities(stories, countries=countries, max_entities=max_entities)
    log(f"stage2 : {len(df)} lignes (dépêche x émetteur), {df['isin_code'].nunique()} ISIN")
    flags = pd.DataFrame([classify_headline(h) for h in df.headline.values], index=df.index)
    df = pd.concat([df, flags], axis=1)
    pt = pd.DataFrame([extract_pt_revision(h, b) for h, b in zip(df.headline.values, df.body.values)], index=df.index)
    df = pd.concat([df, pt], axis=1)
    df = novelty_scores(df, window_days=window_days)
    df["body_len"] = df.body.str.len()
    df["n_topics"] = df.topics.str.count(r"\S+")
    keep = ["tid", "isin_code", "cusip9", "release_time", "story_type", "n_ent", "body_len", "n_topics",
            "novelty", "max_sim", "n_prior", "pt_up", "pt_down", "upgrade", "downgrade", "initiate",
            "earnings", "ma", "analyst_pos", "analyst_neg", "analyst_any", "pt_new", "pt_old", "pt_rev", "pt_src", "broker", "headline"]
    df = df[keep]
    save_df(df, out_path)
    mention = df.headline.str.contains(r"price (?:target|objective)|\bPT\b", case=False, regex=True)
    n_rev = int(df.pt_rev.notna().sum())
    log(f"  objectifs de cours : {int(mention.sum()):,} titres mentionnent un objectif ; {n_rev:,} révisions chiffrées lues "
        f"({n_rev / max(int(mention.sum()), 1):.0%}) ; {int(df.broker.ne('').sum()):,} avec courtier")
    miss = df[mention & df.pt_rev.isna()].headline.sample(min(40, int((mention & df.pt_rev.isna()).sum())), random_state=0) if (mention & df.pt_rev.isna()).any() else []
    Path(str(out_path)).parent.joinpath("pt_unparsed_sample.txt").write_text("\n".join(map(str, miss)))
    log("  échantillon de titres d'objectif NON lus : data/pt_unparsed_sample.txt (à relire, et à me coller si le taux est bas)")
    log(f"  nouveauté moyenne {df.novelty.mean():.3f} ; analystes {df.analyst_any.mean():.1%} ; résultats {df.earnings.mean():.1%}")
    return df
