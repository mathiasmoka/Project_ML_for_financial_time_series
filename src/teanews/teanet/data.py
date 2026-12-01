"""Model-ready arrays and batches for TEANet (and the price baselines).

Layout (``ModelData``, cached as one .npz in ~/.cache/teanet/model_data):
* ``price[s, j, :]``  = [pa_close, pa_high, pa_low] of stock s on session j (eq. 10-11), 0 if missing
* ``label[s, j]``     = paper label of the movement on session j (1 / 0 / NaN = dead band)
* ``day_start[s, j]``, ``day_count[s, j]`` = the messages whose slot is session j, as a contiguous
  block of ``tokens`` (at most MAX_MESSAGES, the most recent ones)
* ``tokens[m, :]``    = word ids of message m (at most MAX_WORDS), ``lengths[m]``

Sequence of a sample (stock s, target session j), with T = LAG_DAYS positions t = 1..T:
  position t predicts the movement of session j - T + t from the information of session j - T + t - 1
  (its news slot and its price features). Position T is the target (session j), positions 1..T-1
  are the paper's auxiliary trading days.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import config as C
from . import vocab as V


@dataclass
class ModelData:
    tickers: np.ndarray
    sessions: np.ndarray
    price: np.ndarray          # [S, J, 3] float32
    label: np.ndarray          # [S, J] float32 (NaN = no label)
    day_start: np.ndarray      # [S, J] int64
    day_count: np.ndarray      # [S, J] int16
    tokens: np.ndarray         # [M, MAX_WORDS] int32
    lengths: np.ndarray        # [M] int16
    embeddings: np.ndarray     # [V, 50] float32
    stats: dict = field(default_factory=dict)

    @property
    def n_vocab(self) -> int:
        return len(self.embeddings)


def build_model_data(panel: pd.DataFrame, messages: pd.DataFrame, cal: pd.DataFrame,
                     text_field: str = "headline", log=print) -> ModelData:
    t0 = time.time()
    sessions = pd.DatetimeIndex(cal["session"]).sort_values()
    tickers = np.array(sorted(panel["ticker"].unique()))
    S, J = len(tickers), len(sessions)
    s_pos = pd.Series(np.arange(S), index=tickers)
    j_pos = pd.Series(np.arange(J), index=sessions)

    p = panel[panel["date"].isin(sessions)]
    si, ji = s_pos[p["ticker"]].to_numpy(), j_pos[p["date"]].to_numpy()
    price = np.zeros((S, J, 3), dtype=np.float32)
    price[si, ji] = p[["pa_close", "pa_high", "pa_low"]].fillna(0.0).to_numpy(np.float32)
    label = np.full((S, J), np.nan, dtype=np.float32)
    label[si, ji] = p["label"].to_numpy(np.float32)

    # messages: slot in the calendar, most recent MAX_MESSAGES per (stock, slot)
    m = messages.dropna(subset=["slot"])
    m = m[m["ticker"].isin(tickers) & m["slot"].isin(sessions)].copy()
    text = m[text_field].fillna("") if text_field == "headline" else (m["headline"].fillna("") + " . " + m["body_lead"].fillna(""))
    m["toks"] = [V.tokenize(t, tk) for t, tk in zip(text, m["ticker"])]
    m = m[m["toks"].str.len() > 0]
    m = m.sort_values(["ticker", "slot", "release_time"])
    m = m.groupby(["ticker", "slot"], sort=False).tail(C.MAX_MESSAGES)
    m = m.sort_values(["ticker", "slot", "release_time"]).reset_index(drop=True)
    log(f"  tokenised {len(m):,} messages in {time.time() - t0:.0f}s")

    glove = V.load_glove(wanted=set(t for toks in m["toks"] for t in toks), log=log)
    stoi, emb, vstats = V.build_vocab(m["toks"], glove)
    M = len(m)
    tokens = np.zeros((M, C.MAX_WORDS), dtype=np.int32)
    lengths = np.zeros(M, dtype=np.int16)
    for i, toks in enumerate(m["toks"]):
        ids = V.encode(toks, stoi)
        tokens[i, :len(ids)] = ids
        lengths[i] = len(ids)

    ms, mj = s_pos[m["ticker"]].to_numpy(), j_pos[m["slot"]].to_numpy()
    day_start = np.zeros((S, J), dtype=np.int64)
    day_count = np.zeros((S, J), dtype=np.int16)
    key = ms * J + mj
    uniq, first, counts = np.unique(key, return_index=True, return_counts=True)
    day_start.flat[uniq] = first
    day_count.flat[uniq] = counts
    stats = dict(vstats, n_messages=int(M), mean_len=float(lengths.mean()), text_field=text_field,
                 build_seconds=round(time.time() - t0, 1))
    log(f"  vocab {stats['vocab_size']:,} words, GloVe token coverage {stats['token_coverage']:.3f}")
    return ModelData(tickers, sessions.to_numpy(), price, label, day_start, day_count, tokens, lengths, emb, stats)


def save(md: ModelData, name: str) -> None:
    d = C.cache_dir("model_data")
    np.savez_compressed(d / f"{name}.npz", tickers=md.tickers, sessions=md.sessions.astype("datetime64[ns]"),
                        price=md.price, label=md.label, day_start=md.day_start, day_count=md.day_count,
                        tokens=md.tokens, lengths=md.lengths, embeddings=md.embeddings)
    (d / f"{name}.json").write_text(json.dumps(md.stats, indent=1))


def load(name: str) -> ModelData | None:
    d = C.cache_dir("model_data")
    f = d / f"{name}.npz"
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=False)
    stats = json.loads((d / f"{name}.json").read_text())
    return ModelData(z["tickers"], z["sessions"], z["price"], z["label"], z["day_start"], z["day_count"],
                     z["tokens"], z["lengths"], z["embeddings"], stats)


def sample_positions(md: ModelData, samples: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(stock index, session index of the target day) for each sample row."""
    s_pos = pd.Series(np.arange(len(md.tickers)), index=md.tickers)
    j_pos = pd.Series(np.arange(len(md.sessions)), index=pd.DatetimeIndex(md.sessions))
    return s_pos[samples["ticker"]].to_numpy(), j_pos[samples["date"]].to_numpy()


def make_batch(md: ModelData, s: np.ndarray, j: np.ndarray, T: int = C.LAG_DAYS, with_text: bool = True,
               text_offset: int = 0) -> dict:
    """Numpy batch for B samples (stock s[b], target session j[b]).

    ``text_offset=1`` is a deliberate LOOK-AHEAD diagnostic only: each position then reads the news
    slot of the very session whose movement it predicts (same-day news), to check that the text
    pipeline can extract signal at all. Never use it for a reported model."""
    B = len(s)
    pos = j[:, None] - T + np.arange(1, T + 1)[None, :]      # movement sessions of positions 1..T
    info = pos - 1                                           # information sessions
    batch = {"price": md.price[s[:, None], info],            # [B, T, 3]
             "labels": md.label[s[:, None], pos]}            # [B, T]  (last = target)
    if with_text:
        tinfo = info + text_offset
        cnt = md.day_count[s[:, None], tinfo].astype(np.int64)  # [B, T]
        start = md.day_start[s[:, None], tinfo]
        K = max(int(cnt.max()), 1)
        bb, tt = np.nonzero(cnt)
        rep = cnt[bb, tt]
        b_idx = np.repeat(bb, rep)
        t_idx = np.repeat(tt, rep)
        k_idx = np.concatenate([np.arange(c) for c in rep]) if len(rep) else np.zeros(0, dtype=np.int64)
        m_idx = np.repeat(start[bb, tt], rep) + k_idx
        L = max(int(md.lengths[m_idx].max()) if len(m_idx) else 1, 1)
        batch.update(tokens=md.tokens[m_idx, :L], msg_b=b_idx, msg_t=t_idx, msg_k=k_idx, K=K)
    return batch


def price_window_features(md: ModelData, s: np.ndarray, j: np.ndarray, T: int = C.LAG_DAYS) -> np.ndarray:
    """[B, 3*T] lagged price features of sessions j-T .. j-1 (for the logistic baseline)."""
    info = j[:, None] - T + np.arange(T)[None, :]
    return md.price[s[:, None], info].reshape(len(s), -1)
