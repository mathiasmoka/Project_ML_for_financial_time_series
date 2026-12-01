"""Reference models, evaluated exactly like TEANet (same samples, same metrics).

* ``majority``       : constant probability = share of rises among labelled train samples.
                       Accuracy = base rate, MCC = 0 by construction: the floor any model must beat.
* ``logistic_price`` : logistic regression on the 15 lagged price features of the lag window
                       ([close, high, low] / previous close - 1 over 5 sessions), standardised.
                       The paper's ARIMA baseline also uses prices only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .teanet import data as D


def _eval_rows(samples: pd.DataFrame, splits=("validation", "test")) -> pd.DataFrame:
    return samples[samples["split"].isin(splits)]


def majority(samples: pd.DataFrame) -> pd.DataFrame:
    tr = samples[(samples["split"] == "train") & samples["labelled"]]
    p = float(tr["label"].mean())
    return _eval_rows(samples)[["ticker", "date"]].assign(p_up=p)


def logistic_price(md: D.ModelData, samples: pd.DataFrame, C_reg: float = 1.0) -> pd.DataFrame:
    tr = samples[(samples["split"] == "train") & samples["labelled"]]
    X_tr = D.price_window_features(md, *D.sample_positions(md, tr))
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C_reg, max_iter=2000))
    clf.fit(X_tr, tr["label"].astype(int))
    ev = _eval_rows(samples)
    X = D.price_window_features(md, *D.sample_positions(md, ev))
    return ev[["ticker", "date"]].assign(p_up=clf.predict_proba(X)[:, 1])
