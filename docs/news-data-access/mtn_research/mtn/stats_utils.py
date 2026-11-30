"""Statistiques sans dépendance lourde : Newey-West, clusters, Fama-MacBeth."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats


def nw_mean_t(x, lags: int = 5):
    """Moyenne d'une série et t de Newey-West (poids de Bartlett)."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    T = len(x)
    if T < lags + 5:
        return np.nan, np.nan, T
    m = x.mean()
    e = x - m
    v = e @ e / T
    for l in range(1, lags + 1):
        v += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / T
    se = np.sqrt(max(v, 1e-30) / T)
    return m, m / se, T


def cluster_mean_t(values, clusters):
    """Moyenne et t avec erreurs groupées (par ex. par date d'événement)."""
    v = pd.Series(values).reset_index(drop=True)
    c = pd.Series(clusters).reset_index(drop=True)
    ok = v.notna()
    v, c = v[ok], c[ok]
    n = len(v)
    if n < 10 or c.nunique() < 5:
        return np.nan, np.nan, n
    m = v.mean()
    s = (v - m).groupby(c).sum()
    se = np.sqrt((s ** 2).sum()) / n
    return m, m / se, n


def winsor(s: pd.Series, p: float = 0.01) -> pd.Series:
    lo, hi = s.quantile([p, 1 - p])
    return s.clip(lo, hi)


def fama_macbeth(df: pd.DataFrame, y: str, xs: list[str], date: str = "date", min_obs: int = 100, lags: int = 5,
                 standardize: bool = True) -> pd.DataFrame:
    """Régressions transversales quotidiennes puis moyenne des coefficients (t de Newey-West).
    Régresseurs winsorisés (1 %) et standardisés chaque jour : un coefficient = effet d'un écart-type."""
    betas, dates = [], []
    for d, g in df[[date, y] + xs].dropna().groupby(date):
        if len(g) < min_obs:
            continue
        X = g[xs].astype(float).apply(winsor)
        if standardize:
            sd = X.std().replace(0, np.nan)
            X = (X - X.mean()) / sd
        X = X.fillna(0.0).values
        X = np.column_stack([np.ones(len(X)), X])
        yy = winsor(g[y]).values
        b, *_ = np.linalg.lstsq(X, yy, rcond=None)
        betas.append(b)
        dates.append(d)
    if not betas:
        return pd.DataFrame()
    B = pd.DataFrame(betas, index=dates, columns=["const"] + xs)
    rows = []
    for c in B.columns:
        m, t, T = nw_mean_t(B[c].values, lags)
        rows.append(dict(var=c, coef=m, t_nw=t, n_days=T, p=2 * (1 - stats.norm.cdf(abs(t))) if t == t else np.nan))
    return pd.DataFrame(rows)


def fe_ols_cluster(df: pd.DataFrame, y: str, xs: list[str], fe: str = "date", cluster: str = "date") -> pd.DataFrame:
    """MCO avec effets fixes (moyennes retirées par `fe`), régresseurs winsorisés/standardisés globalement,
    erreurs-types robustes groupées par `cluster` (sandwich CR0 avec correction G/(G-1))."""
    d = df[list(dict.fromkeys([fe, cluster, y] + xs))].dropna().copy()
    for c in xs + [y]:
        d[c] = winsor(d[c].astype(float))
    for c in xs:
        sd = d[c].std()
        d[c] = (d[c] - d[c].mean()) / (sd if sd > 0 else 1.0)
    g = d.groupby(fe)
    Y = (d[y] - g[y].transform("mean")).values
    X = np.column_stack([(d[c] - g[c].transform("mean")).values for c in xs])
    keep = X.std(axis=0) > 1e-12  # régresseur sans variation après effets fixes : retiré (ex. aucun jour de résultats)
    xs_all = list(xs)
    xs = [c for c, k in zip(xs, keep) if k]
    X = X[:, keep]
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ (X.T @ Y)
    u = Y - X @ b
    cl = d[cluster].values
    codes, G = pd.factorize(cl)
    S = np.zeros((len(xs), len(xs)))
    for k in range(len(G)):
        m = codes == k
        sk = X[m].T @ u[m]
        S += np.outer(sk, sk)
    V = XtX_inv @ S @ XtX_inv * (len(G) / max(len(G) - 1, 1))
    se = np.sqrt(np.diag(V))
    t = b / se
    res = pd.DataFrame(dict(var=xs, coef=b, se=se, t_nw=t, n_days=len(G), n_obs=len(d),
                            p=2 * (1 - stats.norm.cdf(np.abs(t)))))
    return res
