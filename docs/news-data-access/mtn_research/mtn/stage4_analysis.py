"""Étape 4 : trois hypothèses pré-spécifiées + validation hors échantillon.

H1 (attention)   : une intensité de dépêches anormale à t prédit |AR| et le volume anormal à t+1.
H2 (nouveauté)   : (MCO à effets fixes date, erreurs groupées par date) à intensité donnée, une dépêche NOUVELLE déplace davantage le prix le jour même (|AR_t|).
H3 (analystes)   : les titres d'actions d'analystes (objectif de cours, relèvement/abaissement) sont suivis
                   de rendements anormaux de même signe ; l'effet est plus fort si l'information est nouvelle.
OOS              : walk-forward mensuel, la news améliore-t-elle la prédiction d'un gros mouvement (décile haut) ?
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .stats_utils import cluster_mean_t, fama_macbeth, fe_ols_cluster


# ---------------------------------------------------------------- H1 / H2
def run_h1(p: pd.DataFrame) -> pd.DataFrame:
    ctrl = ["absar", "absar_l1", "lvol_abn", "size_proxy"]
    rows = []
    for y in ["absar_f1", "lvol_abn_f1"]:
        r = fama_macbeth(p, y, ["abn_intensity"] + ctrl)
        r.insert(0, "y", y)
        rows.append(r)
    return pd.concat(rows, ignore_index=True)


def run_h2(p: pd.DataFrame) -> pd.DataFrame:
    s = p[p.n_stories > 0].copy()
    s["log_n"] = np.log1p(s.n_stories)
    s["nov_x_earn"] = s.novelty_max * s.earnings
    rows = []
    for y in ["absar", "lvol_abn"]:
        r = fe_ols_cluster(s, y, ["novelty_max", "log_n", "earnings", "absar_l1", "lvol_abn_l1", "size_proxy"])
        r.insert(0, "y", y)
        rows.append(r)
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- H3 : étude d'événement
def _ar_wide(p: pd.DataFrame):
    W = p.pivot(index="date", columns="key", values="ar")
    return W, {d: i for i, d in enumerate(W.index)}, {k: j for j, k in enumerate(W.columns)}


def event_windows(p: pd.DataFrame, ev: pd.DataFrame, rel=range(-5, 11)) -> pd.DataFrame:
    """Une ligne par événement (key, date) avec AR aux jours relatifs rel (0 = séance de réaction)."""
    W, di, ki = _ar_wide(p)
    A = W.values
    out = []
    for r in ev.itertuples():
        i, j = di.get(r.date), ki.get(r.key)
        if i is None or j is None:
            continue
        row = {"key": r.key, "date": r.date}
        for k in rel:
            row[f"ar_{k}"] = A[i + k, j] if 0 <= i + k < len(A) else np.nan
        out.append(row)
    return pd.DataFrame(out)


def run_h3(p: pd.DataFrame, min_sep: int = 5):
    base = p[p.analyst_any > 0][["key", "date", "analyst_pos", "analyst_neg", "initiate", "earnings", "novelty_min", "novelty_max", "n_stories"]].copy()
    base["direction"] = np.where((base.analyst_pos > 0) & (base.analyst_neg == 0), "positif",
                                 np.where((base.analyst_neg > 0) & (base.analyst_pos == 0), "négatif", "mixte"))
    base = base[base.direction != "mixte"]
    # séparation : pas d'autre événement analyste du même titre dans les `min_sep` séances précédentes
    base = base.sort_values(["key", "date"])
    gap = base.groupby("key").date.diff().dt.days
    base = base[(gap.isna()) | (gap > min_sep * 1.4)]
    W = event_windows(p, base)
    ev = base.merge(W, on=["key", "date"])
    ev["car_01"] = ev[["ar_0", "ar_1"]].sum(axis=1, min_count=2)
    ev["car_26"] = ev[[f"ar_{k}" for k in range(2, 7)]].sum(axis=1, min_count=5)
    ev["car_pre"] = ev[[f"ar_{k}" for k in range(-5, 0)]].sum(axis=1, min_count=5)
    ev["signed_01"] = np.where(ev.direction == "positif", 1, -1) * ev.car_01
    ev["signed_26"] = np.where(ev.direction == "positif", 1, -1) * ev.car_26
    ev["nov_tercile"] = pd.qcut(ev.novelty_max.rank(method="first"), 3, labels=["faible", "moyenne", "élevée"])
    rows = []

    def add(label, sub):
        for col, nm in [("car_pre", "CAR[-5,-1]"), ("car_01", "CAR[0,+1]"), ("car_26", "CAR[+2,+6]")]:
            m, t, n = cluster_mean_t(sub[col], sub.date)
            rows.append(dict(groupe=label, fenetre=nm, car_moyen_bp=m * 1e4 if m == m else np.nan, t_cluster=t, n=n))

    for d in ["positif", "négatif"]:
        add(d, ev[ev.direction == d])
        add(f"{d} · hors résultats", ev[(ev.direction == d) & (ev.earnings == 0)])
        for tq in ["faible", "élevée"]:
            add(f"{d} · nouveauté {tq}", ev[(ev.direction == d) & (ev.nov_tercile == tq)])
    # pente : CAR signé selon que l'information est nouvelle
    m1, t1, n1 = cluster_mean_t(ev[ev.nov_tercile == "élevée"].signed_01, ev[ev.nov_tercile == "élevée"].date)
    m0, t0, n0 = cluster_mean_t(ev[ev.nov_tercile == "faible"].signed_01, ev[ev.nov_tercile == "faible"].date)
    diff = pd.DataFrame([dict(contraste="CAR[0,+1] signé : nouveauté élevée - faible (bp)", valeur_bp=(m1 - m0) * 1e4,
                              n_haut=n1, n_bas=n0)])
    # trajectoire moyenne signée, pour la figure
    path = {}
    for d in ["positif", "négatif"]:
        sub = ev[ev.direction == d]
        path[d] = [sub[f"ar_{k}"].mean() for k in range(-5, 11)]
    return pd.DataFrame(rows), diff, path, ev


# ---------------------------------------------------------------- OOS
def run_oos(p: pd.DataFrame, min_train_months: int = 6, max_train_rows: int = 400_000, seed: int = 0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    base_x = ["absar", "absar_l1", "lvol_abn", "size_proxy"]
    news_x = base_x + ["abn_intensity", "novelty_max", "n_stories", "analyst_pos", "analyst_neg", "earnings", "ma"]
    d = p.dropna(subset=base_x + ["absar_f1"]).copy()
    d["novelty_max"] = d.novelty_max.fillna(0.0)
    d["novelty_max"] = np.where(d.n_stories > 0, d.novelty_max, 0.0)
    d["abn_intensity"] = d.abn_intensity.fillna(0.0)
    thr = d.groupby("date").absar_f1.transform(lambda s: s.quantile(0.9))
    d["y"] = (d.absar_f1 >= thr).astype(int)
    for c in base_x + ["abn_intensity"]:
        d[c] = d[c].clip(d[c].quantile(0.005), d[c].quantile(0.995))
    d["month"] = d.date.dt.to_period("M")
    months = sorted(d.month.unique())
    rng = np.random.default_rng(seed)
    res = []
    for k in range(min_train_months, len(months)):
        tr = d[d.month < months[k]]
        te = d[d.month == months[k]]
        if te.y.nunique() < 2 or len(tr) < 5000:
            continue
        if len(tr) > max_train_rows:
            tr = tr.iloc[rng.choice(len(tr), max_train_rows, replace=False)]
        rec = {"month": str(months[k]), "n_test": len(te)}
        for name, xs in [("base", base_x), ("news", news_x)]:
            sc = StandardScaler().fit(tr[xs])
            m = LogisticRegression(max_iter=300, C=1.0).fit(sc.transform(tr[xs]), tr.y)
            rec[f"auc_{name}"] = roc_auc_score(te.y, m.predict_proba(sc.transform(te[xs]))[:, 1])
        res.append(rec)
    R = pd.DataFrame(res)
    if R.empty:
        return R, {}
    R["gain"] = R.auc_news - R.auc_base
    rng = np.random.default_rng(1)
    boots = [R.gain.sample(len(R), replace=True, random_state=int(s)).mean() for s in rng.integers(0, 1e9, 2000)]
    summ = dict(auc_base=R.auc_base.mean(), auc_news=R.auc_news.mean(), gain=R.gain.mean(),
                gain_ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                share_months_better=float((R.gain > 0).mean()), n_months=len(R))
    return R, summ


# ---------------------------------------------------------------- figures + orchestration
def make_figures(out: Path, path: dict, h1: pd.DataFrame, h2: pd.DataFrame, oos: pd.DataFrame, panel: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    if path:
        fig, ax = plt.subplots(figsize=(6, 3.6))
        xs = list(range(-5, 11))
        for d, c in [("positif", "#1E6B74"), ("négatif", "#9A5712")]:
            ax.plot(xs, np.cumsum(np.nan_to_num(path[d])) * 1e4, marker="o", ms=3, color=c, label=f"Action d'analyste {d}")
        ax.axvline(-0.5, color="grey", ls="--", lw=0.8)
        ax.axhline(0, color="black", lw=0.5)
        ax.set_xlabel("Séances relatives à la réaction (0 = première séance après publication)")
        ax.set_ylabel("Rendement anormal cumulé (points de base)")
        ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(out / "fig_event_study.png", dpi=200); plt.close(fig)
    for name, tab, ylab in [("fig_h1", h1, "H1"), ("fig_h2", h2, "H2")]:
        if tab is None or tab.empty:
            continue
        t = tab[tab["var"].isin(["abn_intensity", "novelty_max", "log_n", "earnings"])]
        fig, ax = plt.subplots(figsize=(6, 3 + 0.25 * len(t)))
        lab = [f"{r.y} ~ {r['var']}" for _, r in t.iterrows()]
        se = (t.coef / t.t_nw).abs()
        ax.errorbar(t.coef, range(len(t)), xerr=1.96 * se, fmt="o", color="#1E6B74")
        ax.axvline(0, color="black", lw=0.5)
        ax.set_yticks(range(len(t))); ax.set_yticklabels(lab)
        ax.set_xlabel("Coefficient Fama-MacBeth (régresseur standardisé), IC 95 % Newey-West")
        ax.set_title(ylab)
        fig.tight_layout(); fig.savefig(out / f"{name}.png", dpi=200); plt.close(fig)
    if oos is not None and not oos.empty:
        fig, ax = plt.subplots(figsize=(6, 3.4))
        ax.plot(oos.month, oos.auc_base, label="Référence (marché seul)", color="grey")
        ax.plot(oos.month, oos.auc_news, label="Avec dépêches", color="#1E6B74")
        ax.set_ylabel("AUC hors échantillon"); ax.tick_params(axis="x", rotation=60)
        ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(out / "fig_oos_auc.png", dpi=200); plt.close(fig)
    daily = panel.groupby("date").n_stories.sum()
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.plot(daily.index, daily.values, lw=0.8, color="#1E6B74")
    ax.set_ylabel("Dépêches rattachées à un titre / jour")
    fig.tight_layout(); fig.savefig(out / "fig_news_flow.png", dpi=200); plt.close(fig)


def run_all(panel_df: pd.DataFrame, out_dir: str | Path, log=print) -> dict:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    p = panel_df.copy()
    log("H1 …"); h1 = run_h1(p); h1.to_csv(out / "h1_fama_macbeth.csv", index=False)
    log("H2 …"); h2 = run_h2(p); h2.to_csv(out / "h2_fama_macbeth.csv", index=False)
    log("H3 …"); h3, diff, path, ev = run_h3(p)
    h3.to_csv(out / "h3_event_study.csv", index=False); diff.to_csv(out / "h3_novelty_contrast.csv", index=False)
    log("OOS …"); oos, summ = run_oos(p); oos.to_csv(out / "oos_monthly.csv", index=False)
    make_figures(out / "figures", path, h1, h2, oos, p)
    summary = dict(
        n_rows=len(p), n_titres=int(p.key.nunique()), date_min=str(p.date.min().date()), date_max=str(p.date.max().date()),
        n_news_days=int((p.n_stories > 0).sum()), n_analyst_days=int((p.analyst_any > 0).sum()),
        n_events_h3=int(len(ev)), oos=summ,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    log(json.dumps(summary, indent=2, default=float))
    return dict(h1=h1, h2=h2, h3=h3, diff=diff, oos=oos, summary=summary)
