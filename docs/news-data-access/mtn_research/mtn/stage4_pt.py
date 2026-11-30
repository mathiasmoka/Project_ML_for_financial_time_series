"""Étude principale : révisions d'objectif de cours lues dans le fil MT Newswires.

Questions (pré-spécifiées, voir README) :
  A. magnitude : la réaction CAR[0,+1] croît-elle avec l'ampleur signée de la révision (nouvel objectif / ancien - 1) ?
  B. nouveauté : la réaction est-elle plus forte quand l'information est nouvelle (peu de dépêches comparables dans les
     30 jours) et moins forte quand d'autres révisions du même titre ont déjà eu lieu dans les 7 jours (« foule ») ?
  C. dérive    : y a-t-il continuation ou renversement sur [+2,+20] ?
Contrôles de placebo : CAR[-5,-1] (anticipation ou fuite), effet sur les « non-révisions » (autres actions d'analystes).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .stats_utils import cluster_mean_t, fe_ols_cluster, winsor

REL = list(range(-20, 21))


def build_pt_events(linked: pd.DataFrame, panel: pd.DataFrame, max_entities: int = 1, log=print) -> pd.DataFrame:
    ev = linked[linked.pt_rev.notna() & (linked.n_ent <= max_entities)].copy()
    ev["date"] = pd.to_datetime(ev.trade_date)
    n0 = len(ev)
    # foule : autres révisions du même titre dans les 7 jours calendaires précédents (avant agrégation journalière)
    ev = ev.sort_values(["key", "release_time"])
    t = ev.release_time.values.astype("datetime64[s]").astype(np.int64)
    crowd = np.zeros(len(ev), dtype=int)
    for _, idx in ev.groupby("key", sort=False).indices.items():
        tt = t[idx]
        for a, i in enumerate(idx):
            crowd[i] = int(((tt[:a] >= tt[a] - 7 * 86400)).sum())
    ev["n_prior_pt7"] = crowd
    # une ligne par (titre, séance de réaction)
    g = ev.groupby(["key", "date"])
    e = g.agg(pt_rev=("pt_rev", "mean"), pt_new=("pt_new", "mean"), n_rev=("tid", "nunique"), novelty=("novelty", "mean"),
              earnings=("earnings", "max"), n_prior_pt7=("n_prior_pt7", "max"), broker=("broker", "first"),
              release_time=("release_time", "min")).reset_index()
    log(f"  événements : {n0:,} révisions -> {len(e):,} titre-séances")
    # fenêtres de rendements anormaux et prix de la veille
    pv = panel.sort_values(["key", "date"])
    A = pv.pivot(index="date", columns="key", values="ar")
    P = pv.pivot(index="date", columns="key", values="prc")
    S = pv.pivot(index="date", columns="key", values="size_proxy")
    di = {d: i for i, d in enumerate(A.index)}; ki = {k: j for j, k in enumerate(A.columns)}
    Av, Pv, Sv = A.values, P.values, S.values
    rows = []
    for r in e.itertuples():
        i, j = di.get(r.date), ki.get(r.key)
        if i is None or j is None or i < 1:
            rows.append(None); continue
        d = {f"ar_{k}": (Av[i + k, j] if 0 <= i + k < len(Av) else np.nan) for k in REL}
        d["prc_prev"] = Pv[i - 1, j]
        d["size"] = Sv[i, j]
        rows.append(d)
    W = pd.DataFrame([r if r is not None else {} for r in rows], index=e.index)
    e = pd.concat([e, W], axis=1).dropna(subset=["ar_0"])
    ar = lambda a, b: e[[f"ar_{k}" for k in range(a, b + 1)]].sum(axis=1, min_count=b - a + 1) * 1e4  # points de base
    e["car_01"], e["car_pre5"], e["runup20"] = ar(0, 1), ar(-5, -1), ar(-20, -1)
    e["drift_2_20"] = ar(2, 20)
    e["upside"] = e.pt_new / e.prc_prev - 1.0
    e["rev_w"] = winsor(e.pt_rev, 0.01)
    e["upside_w"] = winsor(e.upside.replace([np.inf, -np.inf], np.nan).fillna(e.upside.median()), 0.01)
    e["crowd"] = np.log1p(e.n_prior_pt7)
    e["log_n_rev"] = np.log1p(e.n_rev)
    e["rev_pos"] = e.rev_w.clip(lower=0)
    e["rev_neg"] = e.rev_w.clip(upper=0)
    z = lambda s: (s - s.mean()) / (s.std() if s.std() > 0 else 1.0)
    e["rev_z"], e["nov_z"], e["crowd_z"] = z(e.rev_w), z(e.novelty.fillna(e.novelty.median())), z(e.crowd)
    e["rev_x_nov"], e["rev_x_crowd"] = e.rev_z * e.nov_z, e.rev_z * e.crowd_z
    log(f"  échantillon d'analyse : {len(e):,} événements, {e.key.nunique():,} titres, "
        f"{e.date.min().date()} -> {e.date.max().date()} ; ampleur médiane |rev| = {e.pt_rev.abs().median():.1%}")
    return e


def _tidy(tab: pd.DataFrame, model: str, y: str) -> pd.DataFrame:
    tab = tab.copy(); tab.insert(0, "modele", model); tab.insert(1, "y", y)
    return tab


def run_models(e: pd.DataFrame) -> pd.DataFrame:
    ctl = ["size", "runup20", "earnings", "log_n_rev"]
    specs = [
        ("A1 magnitude", "car_01", ["rev_z"] + ctl),
        ("A2 asymétrie", "car_01", ["rev_pos", "rev_neg"] + ctl),
        ("A3 + potentiel implicite", "car_01", ["rev_z", "upside_w"] + ctl),
        ("B nouveauté et foule", "car_01", ["rev_z", "nov_z", "crowd_z", "rev_x_nov", "rev_x_crowd"] + ctl),
        ("C dérive [+2,+20]", "drift_2_20", ["rev_z"] + ctl),
        ("P placebo [-5,-1]", "car_pre5", ["rev_z"] + ctl),
    ]
    out = []
    for name, y, xs in specs:
        r = fe_ols_cluster(e, y, xs, fe="date", cluster="date")
        out.append(_tidy(r, name, y))
    # robustesse : erreurs groupées par titre
    r = fe_ols_cluster(e, "car_01", ["rev_z"] + ctl, fe="date", cluster="key")
    out.append(_tidy(r, "A1 (cluster titre)", "car_01"))
    # robustesse : hors jours de résultats, et hors événements multiples le même jour
    r = fe_ols_cluster(e[e.earnings == 0], "car_01", ["rev_z", "size", "runup20", "log_n_rev"], fe="date", cluster="date")
    out.append(_tidy(r, "A1 hors résultats", "car_01"))
    r = fe_ols_cluster(e[e.n_rev == 1], "car_01", ["rev_z"] + ctl[:3], fe="date", cluster="date")
    out.append(_tidy(r, "A1 une révision/jour", "car_01"))
    return pd.concat(out, ignore_index=True)


def quintiles(e: pd.DataFrame) -> pd.DataFrame:
    e = e.copy()
    e["q"] = pd.qcut(e.rev_w.rank(method="first"), 5, labels=["Q1 (baisses fortes)", "Q2", "Q3", "Q4", "Q5 (hausses fortes)"])
    rows = []
    for q, g in e.groupby("q", observed=True):
        for col, nm in [("car_pre5", "CAR[-5,-1]"), ("car_01", "CAR[0,+1]"), ("drift_2_20", "CAR[+2,+20]")]:
            m, t, n = cluster_mean_t(g[col], g.date)
            rows.append(dict(quintile=q, fenetre=nm, car_bp=m, t_cluster=t, n=n, rev_moyenne=g.pt_rev.mean()))
    return pd.DataFrame(rows)


def figures(out: Path, e: pd.DataFrame, qt: pd.DataFrame, models: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    # trajectoires par signe
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for lab, sub, c in [("Hausses d'objectif", e[e.pt_rev > 0], "#1E6B74"), ("Baisses d'objectif", e[e.pt_rev < 0], "#9A5712")]:
        m = np.array([sub[f"ar_{k}"].mean() for k in REL]) * 1e4
        m = np.nan_to_num(m)
        ax.plot(REL, np.cumsum(m) - np.cumsum(m)[REL.index(-1)], color=c, label=f"{lab} (n={len(sub):,})", lw=1.8)
    ax.axvline(-0.5, color="grey", ls="--", lw=0.8); ax.axhline(0, color="black", lw=0.5)
    ax.set_xlabel("Séances relatives à la réaction (0 = première séance après publication)")
    ax.set_ylabel("Rendement anormal cumulé (pb), base 0 en t = -1"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out / "fig_paths.png", dpi=200); plt.close(fig)
    # quintiles
    q = qt[qt.fenetre == "CAR[0,+1]"]
    if len(q):
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.bar(range(len(q)), q.car_bp, color="#1E6B74", yerr=(q.car_bp / q.t_cluster).abs() * 1.96, capsize=3)
        ax.set_xticks(range(len(q))); ax.set_xticklabels([s.split(" ")[0] for s in q.quintile])
        ax.axhline(0, color="black", lw=0.5); ax.set_ylabel("CAR[0,+1] moyen (pb)"); ax.set_xlabel("Quintile d'ampleur de la révision")
        fig.tight_layout(); fig.savefig(out / "fig_quintiles.png", dpi=200); plt.close(fig)
    # coefficients de la régression principale
    m = models[(models.modele == "B nouveauté et foule") & models["var"].isin(["rev_z", "nov_z", "crowd_z", "rev_x_nov", "rev_x_crowd"])]
    if len(m):
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.errorbar(m.coef, range(len(m)), xerr=1.96 * m.se, fmt="o", color="#1E6B74")
        ax.axvline(0, color="black", lw=0.5); ax.set_yticks(range(len(m))); ax.set_yticklabels(m["var"])
        ax.set_xlabel("Effet sur CAR[0,+1] (pb) pour 1 écart-type, IC 95 % (erreurs groupées par date)")
        fig.tight_layout(); fig.savefig(out / "fig_coefs_B.png", dpi=200); plt.close(fig)


def run(panel: pd.DataFrame, linked: pd.DataFrame, out_dir, log=print) -> dict:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    e = build_pt_events(linked, panel, log=log)
    if len(e) < 200:
        log("  ATTENTION : moins de 200 événements exploitables, résultats non interprétables")
    models = run_models(e); models.to_csv(out / "pt_models.csv", index=False)
    qt = quintiles(e); qt.to_csv(out / "pt_quintiles.csv", index=False)
    e.drop(columns=[c for c in e.columns if c.startswith("ar_")]).to_csv(out / "pt_events.csv", index=False)
    figures(out / "figures", e, qt, models)
    summ = dict(
        n_events=int(len(e)), n_firms=int(e.key.nunique()), date_min=str(e.date.min().date()), date_max=str(e.date.max().date()),
        median_abs_rev=float(e.pt_rev.abs().median()), share_up=float((e.pt_rev > 0).mean()),
        top_brokers=e.broker.replace("", np.nan).value_counts().head(10).to_dict(),
        mean_car01_up_bp=float(e[e.pt_rev > 0].car_01.mean()), mean_car01_down_bp=float(e[e.pt_rev < 0].car_01.mean()),
    )
    (out / "pt_summary.json").write_text(json.dumps(summ, indent=2, default=float))
    log(json.dumps(summ, indent=2, default=float))
    return dict(events=e, models=models, quintiles=qt, summary=summ)
