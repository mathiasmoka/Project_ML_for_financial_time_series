"""TEANet (Zhang et al., 2022) in PyTorch. Equation numbers refer to the paper; choices the paper
leaves open are documented in MODELE.md.

Pipeline for one sample (B samples, T lag positions, K messages per day, L words per message):
  words  --GloVe-->  [L, 50]  --Transformer encoder (5 heads, no positional encoding)-->  [L, 50]
         --masked mean over words-->  message vector m_k                                  (eq. 5-7)
  day    --message attention u = softmax(w_u^T tanh(W_m M)), c = M u^T-->  c_t             (eq. 8-9)
  x_t = [c_t, p_a,t]  (p_a = [close, high, low] / previous close - 1)                      (eq. 10-12)
  h_t = LSTM(x_1..x_t)                                                                     (eq. 13-18)
  d_t = tanh(W_d [x_t, h_t] + b_d)                                                         (eq. 19)
  temporal attention over the auxiliary days D = [d_1..d_{T-1}]:
      v'_i = w_i^T tanh(W_{d,i} D)   (information score)
      v'_m = d_T^T tanh(W_{d,m} D)   (dependency score),   v = softmax(v'_i * v'_m)       (eq. 20-22)
  z_t = softmax(W_y d_t + b_y), t < T                     (auxiliary predictions)          (eq. 23)
  z_T = softmax(W_T [Z v^T, d_T] + b_T)                   (target prediction)              (eq. 24)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import vocab as V


class TEANet(nn.Module):
    def __init__(self, embeddings: np.ndarray, d_model: int = 50, n_heads: int = 5, d_ff: int = 200,
                 n_layers: int = 1, dropout: float = 0.1, hidden: int = 100, d_att: int = 100,
                 use_text: bool = True, use_price: bool = True, train_embeddings: bool = False):
        super().__init__()
        assert use_text or use_price
        self.use_text, self.use_price = use_text, use_price
        if use_text:
            assert embeddings.shape[1] == d_model
            emb = torch.tensor(embeddings)
            self.emb_glove = nn.Embedding.from_pretrained(emb, freeze=not train_embeddings, padding_idx=V.PAD)
            self.emb_special = nn.Embedding(len(V.SPECIALS), d_model, padding_idx=V.PAD)  # <unk>, <tgt> learned
            layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
            self.W_m = nn.Linear(d_model, d_model)
            self.w_u = nn.Linear(d_model, 1, bias=False)
        in_dim = (d_model if use_text else 0) + (3 if use_price else 0)
        self.d_model = d_model
        self.lstm = nn.LSTM(in_dim, hidden, batch_first=True)
        self.W_d = nn.Linear(in_dim + hidden, d_att)
        self.W_di = nn.Linear(d_att, d_att, bias=False)
        self.w_i = nn.Linear(d_att, 1, bias=False)
        self.W_dm = nn.Linear(d_att, d_att, bias=False)
        self.out_aux = nn.Linear(d_att, 2)
        self.out_target = nn.Linear(2 + d_att, 2)

    # --- text -----------------------------------------------------------------------------------
    def encode_messages(self, tokens: torch.Tensor) -> torch.Tensor:
        """[N, L] word ids -> [N, d_model] message vectors (masked mean of encoder outputs)."""
        special = torch.where(tokens < len(V.SPECIALS), tokens, torch.zeros_like(tokens))
        e = self.emb_glove(tokens) + self.emb_special(special)
        pad = tokens == V.PAD
        h = self.encoder(e, src_key_padding_mask=pad)
        keep = (~pad).unsqueeze(-1).float()
        return (h * keep).sum(1) / keep.sum(1).clamp(min=1.0)

    def day_text(self, batch: dict, B: int, T: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Corpus vector c_t per (sample, day) and the message attention weights."""
        K = batch["K"]
        M = torch.zeros(B, T, K, self.d_model)
        mask = torch.zeros(B, T, K, dtype=torch.bool)
        if batch["tokens"].shape[0] > 0:
            m = self.encode_messages(batch["tokens"])
            M[batch["msg_b"], batch["msg_t"], batch["msg_k"]] = m
            mask[batch["msg_b"], batch["msg_t"], batch["msg_k"]] = True
        score = self.w_u(torch.tanh(self.W_m(M))).squeeze(-1).masked_fill(~mask, float("-inf"))
        u = torch.nan_to_num(torch.softmax(score, dim=-1), nan=0.0)   # days without news -> c_t = 0
        c = (u.unsqueeze(-1) * M).sum(2)
        return c, u

    # --- full model -----------------------------------------------------------------------------
    def forward(self, batch: dict) -> dict:
        price = batch["price"]
        B, T, _ = price.shape
        parts = []
        out = {}
        if self.use_text:
            c, u = self.day_text(batch, B, T)
            parts.append(c)
            out["msg_attention"] = u
        if self.use_price:
            parts.append(price)
        x = torch.cat(parts, dim=-1)
        h, _ = self.lstm(x)
        d = torch.tanh(self.W_d(torch.cat([x, h], dim=-1)))           # [B, T, d_att]
        D, d_T = d[:, :-1], d[:, -1]
        aux_logits = self.out_aux(D)                                   # [B, T-1, 2]
        v_i = self.w_i(torch.tanh(self.W_di(D))).squeeze(-1)           # information score
        v_m = (torch.tanh(self.W_dm(D)) * d_T.unsqueeze(1)).sum(-1)    # dependency score
        v = torch.softmax(v_i * v_m, dim=1)                            # [B, T-1]
        Zv = (v.unsqueeze(-1) * torch.softmax(aux_logits, -1)).sum(1)  # [B, 2]
        out.update(logits=self.out_target(torch.cat([Zv, d_T], dim=-1)), aux_logits=aux_logits,
                   temporal_attention=v)
        return out


def teanet_loss(out: dict, labels: torch.Tensor, alpha: float = 0.5) -> tuple[torch.Tensor, dict]:
    """Objective-level temporal auxiliary loss (StockNet, Xu & Cohen 2018, which TEANet follows):
    CE(target) + alpha * sum_t v_t * CE(auxiliary day t), auxiliary days without a label (dead band)
    are masked. ``labels``: [B, T] with NaN for missing; the target (last column) is always set."""
    y_T = labels[:, -1].long()
    loss_T = F.cross_entropy(out["logits"], y_T)
    aux = labels[:, :-1]
    have = ~torch.isnan(aux)
    if alpha > 0 and have.any():
        ce = F.cross_entropy(out["aux_logits"].reshape(-1, 2), torch.nan_to_num(aux, 0.0).long().reshape(-1),
                             reduction="none").reshape(aux.shape)
        loss_aux = (out["temporal_attention"] * ce * have.float()).sum(1).mean()
    else:
        loss_aux = torch.zeros(())
    return loss_T + alpha * loss_aux, {"loss_target": float(loss_T.detach()), "loss_aux": float(loss_aux.detach())}


def to_torch(batch: dict) -> dict:
    out = {"price": torch.from_numpy(batch["price"]).float(), "labels": torch.from_numpy(batch["labels"]).float()}
    if "tokens" in batch:
        out.update(tokens=torch.from_numpy(batch["tokens"]).long(), msg_b=torch.from_numpy(batch["msg_b"]).long(),
                   msg_t=torch.from_numpy(batch["msg_t"]).long(), msg_k=torch.from_numpy(batch["msg_k"]).long(),
                   K=batch["K"])
    return out
