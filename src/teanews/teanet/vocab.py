"""Tokenisation of headlines and GloVe word vectors (paper: GloVe, 50 dimensions).

* Lower-cased word / number tokens; the target stock's ticker, when it appears in the text, is
  replaced by the special token ``<tgt>``. This is how the paper marks the stock position instead
  of using positional encodings ("the location of the mentioned stock symbol s is added to the
  text message"). One-letter tickers (F, T, C, V) are only matched in "(F)" / ":F" forms.
* Vocabulary = tokens of the universe messages that exist in GloVe, plus <pad>=0, <unk>=1,
  <tgt>=2. GloVe vectors are public data (Stanford), cached in ~/.cache/teanet/glove.
"""
from __future__ import annotations

import io
import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from .. import config as C

PAD, UNK, TGT = 0, 1, 2
SPECIALS = ["<pad>", "<unk>", "<tgt>"]
_TOKEN = re.compile(r"<tgt>|[a-z]+(?:'[a-z]+)?|\d+(?:[.,]\d+)*|[$%&]")
GLOVE_DIM = 50
# Hugging Face mirrors of the Stanford files (nlp.stanford.edu is not reachable from the platform)
GLOVE_SOURCES = [("stanfordnlp/glove", "glove.6B.zip", "glove.6B.50d.txt"),
                 ("fse/glove-wiki-gigaword-50", None, None)]


def mark_target(text: str, ticker: str) -> str:
    t = re.escape(ticker)
    if len(ticker) >= 2:
        return re.sub(rf"(?<![A-Za-z0-9.]){t}(?![A-Za-z0-9])", " <tgt> ", text)
    return re.sub(rf"(?<=[(:]){t}(?=[)\s,;])", " <tgt> ", text)


def tokenize(text: str, ticker: str | None = None, max_words: int = C.MAX_WORDS) -> list[str]:
    if ticker:
        text = mark_target(text or "", ticker)
    return _TOKEN.findall((text or "").lower())[:max_words]


def _read_glove_txt(lines, wanted: set[str] | None) -> dict[str, np.ndarray]:
    vecs = {}
    for line in lines:
        if isinstance(line, bytes):
            line = line.decode("utf-8", "ignore")
        w, rest = line.rstrip().split(" ", 1)
        if wanted is None or w in wanted:
            vecs[w] = np.asarray(rest.split(" "), dtype=np.float32)
    return vecs


# StockNet's preprocessed tweets use these placeholders; GloVe Twitter has its own.
_TWITTER_MAP = {"url": "<url>", "at_user": "<user>", "$": "$"}


def glove_key(token: str, source: str = "6B") -> str:
    """Token -> GloVe lookup key (identity for 6B; StockNet placeholders for Twitter)."""
    return _TWITTER_MAP.get(token, token) if source == "twitter" else token


def load_glove(wanted: set[str] | None = None, log=print, source: str = "6B") -> dict[str, np.ndarray]:
    """GloVe 50d vectors as {word: vector}, restricted to ``wanted`` if given.
    ``source``: "6B" (Wikipedia + Gigaword) or "twitter" (Twitter 27B, used by StockNet)."""
    d = C.cache_dir("glove")
    txt = d / ("glove.6B.50d.txt" if source == "6B" else "glove.twitter.27B.50d.txt")
    if not txt.exists():
        from huggingface_hub import hf_hub_download
        repo, fname, member = GLOVE_SOURCES[0]
        if source == "twitter":
            fname, member = "glove.twitter.27B.zip", "glove.twitter.27B.50d.txt"
        log(f"  downloading {fname} from huggingface.co/{repo} (once)")
        z = hf_hub_download(repo_id=repo, filename=fname, cache_dir=str(d / "hf"))
        with zipfile.ZipFile(z) as zf, zf.open(member) as src, open(txt, "wb") as dst:
            while chunk := src.read(1 << 20):
                dst.write(chunk)
    with open(txt, "rb") as f:
        return _read_glove_txt(f, wanted)


def build_vocab(token_lists, glove: dict[str, np.ndarray]) -> tuple[dict[str, int], np.ndarray, dict]:
    counts = Counter(t for toks in token_lists for t in toks)
    words = sorted(w for w in counts if w in glove)
    itos = SPECIALS + words
    stoi = {w: i for i, w in enumerate(itos)}
    emb = np.zeros((len(itos), GLOVE_DIM), dtype=np.float32)
    for w in words:
        emb[stoi[w]] = glove[w]
    n_tok = sum(counts.values())
    covered = sum(c for w, c in counts.items() if w in glove or w == "<tgt>")
    stats = {"vocab_size": len(itos), "distinct_tokens": len(counts), "token_coverage": covered / max(n_tok, 1)}
    return stoi, emb, stats


def encode(tokens: list[str], stoi: dict[str, int]) -> list[int]:
    return [TGT if t == "<tgt>" else stoi.get(t, UNK) for t in tokens]


def glove_cache_path() -> Path:
    return C.cache_dir("glove") / "glove.6B.50d.txt"
