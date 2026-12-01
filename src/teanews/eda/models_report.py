"""Self-contained HTML report on the MODELS (companion of the data EDA report).

Built only from the aggregates versioned in reports/ (reports/models/**/metrics_*.json,
*_training.json, splits.json, reports/stocknet/eda.json), so it can be regenerated anywhere
without data access: ``python scripts/run_models_report.py`` -> reports/models_report.html.
Same style, palette and Plotly helpers as the EDA report (eda/report.py).
"""
from __future__ import annotations

import datetime as dt
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from .report import (AQUA, AXIS, BLUE, CSS, GRAY, GRID, ORANGE, RED, TEXT2, VIOLET, YELLOW, _fig, _line, card,
                     num, pct, table)

PAPER_ACC, PAPER_MCC = 0.6516, 0.3637          # TEANet, dataset 1 (StockNet), Table 2
PAPER_WO_TEXT = (0.5999, 0.1697)               # Table 3
STOCKNET_PUB = (0.5823, 0.0807)                # StockNet as reported in TEANet's Table 2
SLOT_STOCKNET_ACL18 = (0.5360, -0.0248)        # StockNet re-run by Soun et al. (2022)

MODEL_NAMES = {
    "teanet": "TEANet (paper config)", "teanet_decay600": "TEANet, per-epoch LR decay",
    "teanet_wo_text": "TEANet without text", "teanet_teanetproto": "TEANet, TEANet protocol",
    "teanet_snproto": "TEANet, StockNet code protocol", "logistic_price": "Logistic regression on prices",
    "majority": "Majority class",
}
DATASETS = [  # (folder under reports/models, label, main TEANet run)
    ("", "MT Newswires × US equities (ours)", "teanet"),
    ("stocknet_paper", "StockNet original (paper's dataset 1), eq. (11) prices", "teanet_teanetproto"),
    ("stocknet_stocknet", "StockNet original, StockNet preprocessed prices", "teanet_teanetproto"),
    ("acl18_calendar", "ACL18 = StockNet, SLOT archive", "teanet"),
    ("bigdata22_calendar", "BigData22, calendar tweet rule", "teanet"),
    ("bigdata22_strict", "BigData22, strict tweet rule", "teanet"),
]
SHORT = {"": "MT Newswires", "stocknet_paper": "StockNet (paper prices)", "stocknet_stocknet": "StockNet (SN prices)",
         "acl18_calendar": "ACL18 (SLOT copy)", "bigdata22_calendar": "BigData22", "bigdata22_strict": "BigData22 strict"}


# --- loading ------------------------------------------------------------------------------------
def _read(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def load(root: Path) -> dict:
    mdir = root / "reports" / "models"
    out = {"datasets": {}, "eda_stocknet": _read(root / "reports" / "stocknet" / "eda.json")}
    for sub, label, main in DATASETS:
        d = mdir / sub if sub else mdir
        test, val = _read(d / "metrics_test.json"), _read(d / "metrics_validation.json")
        if test is None:
            continue
        trains = {}
        for f in sorted(d.glob("*_training.json")):
            name = f.stem.replace("_training", "")
            if sub:
                name = name.replace(f"{sub}__", "")
            model, seed = name.rsplit("__seed", 1)
            trains.setdefault(model, {})[int(seed)] = _read(f)
        out["datasets"][sub] = {"label": label, "main": main, "test": test, "val": val, "train": trains,
                                "splits": _read(d / "splits.json"),
                                "sanity_test": _read(d / "sanity" / "metrics_test.json")}
    return out


def summarize(metrics: dict) -> pd.DataFrame:
    rows = []
    for model, runs in metrics.items():
        acc = [r["labelled"]["accuracy"] for r in runs]
        mcc = [r["labelled"]["mcc"] for r in runs]
        el = [r.get("labelled_eligible", {}) for r in runs]
        rows.append({
            "model": model, "name": MODEL_NAMES.get(model, model), "runs": len(runs), "n": runs[0]["labelled"]["n"],
            "acc": float(np.mean(acc)), "acc_sd": float(np.std(acc)), "acc_runs": acc,
            "mcc": float(np.mean(mcc)), "mcc_sd": float(np.std(mcc)), "mcc_runs": mcc,
            "auc": float(np.mean([r["labelled"].get("auc", 0.5) for r in runs])),
            "ci0": runs[0]["labelled"].get("mcc_ci95", [np.nan, np.nan]),
            "pred_up": float(np.mean([r["labelled"]["pred_up_share"] for r in runs])),
            "true_up": runs[0]["labelled"]["true_up_share"],
            "sharpe": float(np.mean([r.get("trading", {}).get("sharpe", np.nan) for r in runs])),
            "ann_ret": float(np.mean([r.get("trading", {}).get("ann_return", np.nan) for r in runs])),
            "el_acc": float(np.mean([e.get("accuracy", np.nan) for e in el])) if any(el) else np.nan,
            "el_mcc": float(np.mean([e.get("mcc", np.nan) for e in el])) if any(el) else np.nan,
        })
    return pd.DataFrame(rows)


# --- figures ------------------------------------------------------------------------------------
def fig_headline(data: dict, metric: str = "mcc"):
    """Per dataset: main TEANet seeds (dots) and mean, against the majority class and the paper."""
    f = _fig(height=380, margin=dict(l=190, r=30, t=30, b=55),
             xaxis_title="test MCC" if metric == "mcc" else "test accuracy",
             xaxis_tickformat=".2f" if metric == "mcc" else ".0%")
    ys, first = [], True
    for sub, d in data["datasets"].items():
        s = summarize(d["test"]).set_index("model")
        if d["main"] not in s.index:
            continue
        y = SHORT[sub]
        ys.append(y)
        r = s.loc[d["main"]]
        vals = r[f"{metric}_runs"]
        f.add_trace(go.Scatter(x=vals, y=[y] * len(vals), mode="markers", name="TEANet, one seed",
                               marker=dict(color=BLUE, size=9, opacity=0.45, line=dict(width=0)), showlegend=first,
                               hovertemplate="%{x:.3f}<extra>TEANet seed</extra>"))
        f.add_trace(go.Scatter(x=[r[metric]], y=[y], mode="markers", name="TEANet, mean of seeds",
                               marker=dict(color=BLUE, size=14, symbol="diamond", line=dict(color="#fff", width=2)),
                               showlegend=first, hovertemplate="mean %{x:.3f}<extra>TEANet</extra>"))
        maj = s.loc["majority", metric] if "majority" in s.index else np.nan
        f.add_trace(go.Scatter(x=[maj], y=[y], mode="markers", name="majority class",
                               marker=dict(color=GRAY, size=11, symbol="line-ns-open", line=dict(width=3, color=GRAY)),
                               showlegend=first, hovertemplate="%{x:.3f}<extra>majority</extra>"))
        first = False
    ref = PAPER_MCC if metric == "mcc" else PAPER_ACC
    f.add_vline(x=ref, line=dict(color=RED, width=1.5, dash="dash"))
    f.add_annotation(x=ref, y=1.02, yref="paper", text=f"TEANet paper: {ref:.3f}" if metric == "mcc" else f"TEANet paper: {pct(ref)}",
                     showarrow=False, font=dict(color=RED, size=11), xanchor="right")
    f.update_layout(yaxis=dict(categoryorder="array", categoryarray=ys[::-1], showgrid=False),
                    xaxis=dict(showgrid=True, gridcolor=GRID))
    return f


def fig_gain_vs_majority(data: dict):
    rows = []
    for sub, d in data["datasets"].items():
        s = summarize(d["test"]).set_index("model")
        if d["main"] in s.index and "majority" in s.index:
            g = np.array(s.loc[d["main"], "acc_runs"]) - s.loc["majority", "acc"]
            rows.append((SHORT[sub], g.mean(), g.std()))
    f = _fig(height=330, yaxis_title="accuracy minus majority class", yaxis_tickformat="+.1%")
    f.add_trace(go.Bar(x=[r[0] for r in rows], y=[r[1] for r in rows], marker=dict(color=BLUE, cornerradius=4),
                       error_y=dict(type="data", array=[r[2] for r in rows], color=TEXT2, thickness=1.2, width=5),
                       hovertemplate="%{x}: %{y:+.2%}<extra>TEANet minus majority</extra>"))
    f.add_hline(y=PAPER_ACC - 0.5022, line=dict(color=RED, width=1.5, dash="dash"))
    f.add_annotation(x=0, y=PAPER_ACC - 0.5022, xref="paper", text="paper: +15 points over its 50.2 % base rate",
                     showarrow=False, yshift=10, xanchor="left", font=dict(color=RED, size=11))
    f.add_hline(y=0, line=dict(color=AXIS, width=1))
    return f


def fig_curves(trains: dict, models: list[str], key: str, ytitle: str, fmt: str = ".3f", height: int = 330):
    f = _fig(height=height, xaxis_title="epoch", yaxis_title=ytitle, yaxis_tickformat=fmt)
    colors = [BLUE, ORANGE, AQUA, VIOLET, YELLOW]
    for c, model in zip(colors, models):
        for i, (seed, tr) in enumerate(sorted(trains.get(model, {}).items())):
            h = tr["history"]
            f.add_trace(_line([x["epoch"] for x in h], [x.get(key) for x in h],
                              f"{MODEL_NAMES.get(model, model)}" if i == 0 else None, c, mode="lines+markers",
                              hover="epoch %{x}: %{y:" + fmt + "}<extra>" + f"{model} seed {seed}" + "</extra>"))
            f.data[-1].showlegend = i == 0
            f.data[-1].marker.size = 6
    return f


def fig_lr(trains: dict):
    f = _fig(height=300, xaxis_title="epoch", yaxis_title="learning rate", yaxis_type="log", yaxis_tickformat=".0e")
    for c, model in zip([BLUE, ORANGE], ["teanet", "teanet_decay600"]):
        runs = trains.get(model, {})
        if runs:
            h = runs[sorted(runs)[0]]["history"]
            f.add_trace(_line([x["epoch"] for x in h], [x["lr"] for x in h], MODEL_NAMES[model], c, mode="lines+markers",
                              hover="epoch %{x}: %{y:.1e}<extra></extra>"))
    return f


def fig_bars(labels, values, ytitle, fmt=".3f", colors=None, ref=None, ref_text=None, height=320, err=None):
    f = _fig(height=height, yaxis_title=ytitle, yaxis_tickformat=fmt)
    f.add_trace(go.Bar(x=labels, y=values, marker=dict(color=colors or BLUE, cornerradius=4),
                       error_y=dict(type="data", array=err, color=TEXT2, thickness=1.2, width=5) if err is not None else None,
                       text=[format(v, fmt) if not np.isnan(v) else "" for v in values], textposition="outside",
                       textfont=dict(color=TEXT2, size=11), cliponaxis=False,
                       hovertemplate="%{x}: %{y:" + fmt + "}<extra></extra>"))
    if ref is not None:
        f.add_hline(y=ref, line=dict(color=RED, width=1.5, dash="dash"))
        if ref_text:
            f.add_annotation(x=1, xref="paper", y=ref, text=ref_text, showarrow=False, yshift=10, xanchor="right",
                             font=dict(color=RED, size=11))
    return f


def fig_seed_dots(rows: list[tuple[str, list[float]]], xtitle: str, ref: float | None = None, ref_text: str = "",
                  fmt: str = ".3f", height: int = 320):
    f = _fig(height=height, margin=dict(l=230, r=30, t=30, b=55), xaxis_title=xtitle, xaxis_tickformat=fmt)
    for name, vals in rows:
        f.add_trace(go.Scatter(x=vals, y=[name] * len(vals), mode="markers", showlegend=False,
                               marker=dict(color=BLUE, size=9, opacity=0.5),
                               hovertemplate="%{x:" + fmt + "}<extra>" + name + "</extra>"))
        f.add_trace(go.Scatter(x=[float(np.mean(vals))], y=[name], mode="markers", showlegend=False,
                               marker=dict(color=BLUE, size=14, symbol="diamond", line=dict(color="#fff", width=2)),
                               hovertemplate="mean %{x:" + fmt + "}<extra>" + name + "</extra>"))
    if ref is not None:
        f.add_vline(x=ref, line=dict(color=RED, width=1.5, dash="dash"))
        f.add_annotation(x=ref, y=1.02, yref="paper", text=ref_text, showarrow=False, xanchor="right",
                         font=dict(color=RED, size=11))
    f.add_vline(x=0 if fmt == ".3f" else 0.5, line=dict(color=AXIS, width=1))
    names = [r[0] for r in rows]
    f.update_layout(yaxis=dict(categoryorder="array", categoryarray=names[::-1], showgrid=False),
                    xaxis=dict(showgrid=True, gridcolor=GRID))
    return f


# --- page ---------------------------------------------------------------------------------------
EXTRA_CSS = """
.card .js-plotly-plot,.card .plotly-graph-div{max-width:100%}
.flow{display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin:8px 0 4px}
.flow .box{background:#f3f7fd;border:1px solid #cfe0f6;border-radius:8px;padding:8px 10px;font-size:13px;line-height:1.35}
.flow .box b{display:block;font-size:13.5px}.flow .arr{color:#666;font-size:18px}
.tag{display:inline-block;font-size:11.5px;padding:1px 7px;border-radius:10px;background:#fff1e6;color:#8a4b00;margin-left:6px;vertical-align:middle}
"""


def SHORT_PLUS(g) -> str:
    return f"{g[0]} ({100 * g[1]:+.1f} ± {100 * g[2]:.1f} points)"


def _md_table(df: pd.DataFrame, cols: dict, fmts: dict) -> str:
    d = df[list(cols)].rename(columns=cols)
    return table(d, {cols[k]: v for k, v in fmts.items() if k in cols})


def render(data: dict) -> str:
    ds = data["datasets"]
    mtn = ds.get("")
    sn = ds.get("stocknet_paper")
    S_mtn = summarize(mtn["test"]).set_index("model")
    S_sn = summarize(sn["test"]).set_index("model") if sn else None
    n_runs = sum(len(r) for d in ds.values() for r in d["test"].values())
    mtn_main = S_mtn.loc["teanet"]
    sn_main = S_sn.loc["teanet_teanetproto"] if S_sn is not None else None
    kpis = [
        (str(len(ds)), "dataset configurations evaluated"),
        (num(n_runs), "evaluated runs (models × seeds)"),
        (f"{pct(mtn_main['acc'])}", f"TEANet, MT Newswires test (MCC {mtn_main['mcc']:.3f})"),
        (f"{pct(sn_main['acc'])}" if sn_main is not None else "–", "TEANet, StockNet test, faithful protocol"),
        (f"{pct(PAPER_ACC)}", f"paper's claim on StockNet (MCC {PAPER_MCC:.3f})"),
    ]
    k_html = "".join(f'<div class="kpi"><b>{a}</b><span>{b}</span></div>' for a, b in kpis)
    toc = "".join(f'<a href="#{i}">{t}</a>' for i, t in [
        ("setup", "1 · Set-up"), ("overview", "2 · Overview"), ("mtn", "3 · MT Newswires"),
        ("stocknet", "4 · StockNet (paper's data)"), ("bench", "5 · Tweet benchmarks"),
        ("conclusions", "6 · Conclusions"), ("notes", "7 · Notes")])

    # ---- set-up tables
    split_rows = []
    for sub, d in ds.items():
        sp = d.get("splits") or (ds.get("stocknet_paper", {}).get("splits") if sub.startswith("stocknet") else None) or {}
        summ = {r["split"]: r for r in sp.get("summary", [])}
        te = summ.get("test", {})
        split_rows.append({"dataset": SHORT[sub], "train": f"{summ.get('train', {}).get('from', '')[:7]} → {summ.get('train', {}).get('to', '')[:7]}",
                           "test": f"{te.get('from', '')[:7]} → {te.get('to', '')[:7]}",
                           "labelled train": summ.get("train", {}).get("samples_labelled", np.nan),
                           "labelled test": te.get("samples_labelled", np.nan),
                           "test up share": te.get("up_share_labelled", np.nan)})
    split_df = pd.DataFrame(split_rows)

    flow = """<div class="flow">
<div class="box"><b>Words</b>GloVe-50, ≤ 40 per message</div><span class="arr">→</span>
<div class="box"><b>Transformer encoder</b>5 heads, d=50, no positional encoding</div><span class="arr">→</span>
<div class="box"><b>Message attention</b>≤ 30 messages per day → c<sub>t</sub></div><span class="arr">→</span>
<div class="box"><b>Fusion</b>x<sub>t</sub> = [c<sub>t</sub>, close/high/low ÷ previous close − 1]</div><span class="arr">→</span>
<div class="box"><b>LSTM</b>over the lag days</div><span class="arr">→</span>
<div class="box"><b>Temporal attention</b>information × dependency scores</div><span class="arr">→</span>
<div class="box"><b>Prediction</b>target day + auxiliary days</div></div>"""

    # ---- data-driven sentences
    gains = []
    for sub, d in ds.items():
        sm = summarize(d["test"]).set_index("model")
        if d["main"] in sm.index and "majority" in sm.index:
            g = np.array(sm.loc[d["main"], "acc_runs"]) - sm.loc["majority", "acc"]
            gains.append((SHORT[sub], g.mean(), g.std()))
    gbest = max(gains, key=lambda x: x[1])
    gain_text = (f"No dataset shows a gain beyond seed noise: the largest is {SHORT_PLUS(gbest)}, "
                 f"against +15 points over the base rate in the paper.")

    # ---- overview table
    ov = []
    for sub, d in ds.items():
        s = summarize(d["test"]).set_index("model")
        if d["main"] not in s.index:
            continue
        r = s.loc[d["main"]]
        ov.append({"dataset": SHORT[sub], "test samples": r["n"], "majority acc.": s.loc["majority", "acc"] if "majority" in s.index else np.nan,
                   "TEANet acc.": r["acc"], "± sd": r["acc_sd"], "TEANet MCC": r["mcc"], "MCC ± sd": r["mcc_sd"],
                   "AUC": r["auc"], "seeds": r["runs"]})
    ov_df = pd.DataFrame(ov)
    ov_html = table(ov_df, {"test samples": num, "majority acc.": pct, "TEANet acc.": pct, "± sd": lambda v: pct(v, 2),
                            "TEANet MCC": lambda v: f"{v:.3f}", "MCC ± sd": lambda v: f"{v:.3f}", "AUC": lambda v: f"{v:.3f}"})

    # ---- MT Newswires section
    mt_tab = S_mtn.reset_index()
    mt_html = _md_table(mt_tab, {"name": "model", "runs": "seeds", "acc": "accuracy", "acc_sd": "± sd", "mcc": "MCC",
                                 "auc": "AUC", "pred_up": "predicted up", "sharpe": "trading Sharpe"},
                        {"acc": pct, "acc_sd": lambda v: pct(v, 2), "mcc": lambda v: f"{v:.4f}", "auc": lambda v: f"{v:.3f}",
                         "pred_up": pct, "sharpe": lambda v: f"{v:.2f}"})
    yr = {}
    for run in mtn["test"]["teanet"]:
        for y, v in run["by_year"].items():
            yr.setdefault(y, []).append(v["accuracy"])
    maj_year = {y: v["true_up_share"] for y, v in mtn["test"]["majority"][0]["by_year"].items()}
    yrs = sorted(yr)
    f_year = _fig(height=300, yaxis_title="test accuracy", yaxis_tickformat=".0%", barmode="group")
    f_year.add_trace(go.Bar(x=yrs, y=[np.mean(yr[y]) for y in yrs], name="TEANet (mean of seeds)",
                            marker=dict(color=BLUE, cornerradius=4), hovertemplate="%{x}: %{y:.1%}<extra>TEANet</extra>"))
    f_year.add_trace(go.Bar(x=yrs, y=[max(maj_year[y], 1 - maj_year[y]) for y in yrs], name="best constant prediction",
                            marker=dict(color="#cfcfcf", cornerradius=4), hovertemplate="%{x}: %{y:.1%}<extra>constant</extra>"))
    f_year.update_layout(yaxis_range=[0.45, 0.56])
    beats = [y for y in yrs if np.mean(yr[y]) > max(maj_year[y], 1 - maj_year[y])]
    year_text = ("TEANet does not beat the best constant prediction in any year." if not beats else
                 f"TEANet beats the best constant prediction only in {', '.join(map(str, beats))}, by less than seed noise.")
    sharpe_models = [m for m in ["teanet", "teanet_decay600", "logistic_price", "majority"] if m in S_mtn.index]
    f_sharpe = fig_bars([MODEL_NAMES[m].replace("Majority class", "Always long (majority)") for m in sharpe_models],
                        [S_mtn.loc[m, "sharpe"] for m in sharpe_models], "annualised Sharpe", ".2f",
                        colors=[BLUE, BLUE, ORANGE, GRAY][:len(sharpe_models)])
    sanity_rows = []
    if mtn.get("sanity_test"):
        for k, runs in mtn["sanity_test"].items():
            sanity_rows.append((k.replace("SANITY_same_day_text", "same-day news").replace("_decay600", ", per-epoch LR"),
                                float(np.mean([r["labelled"]["mcc"] for r in runs]))))
    sanity_rows = [("TEANet, previous-day news (real task)", S_mtn.loc["teanet", "mcc"])] + sanity_rows
    f_sanity = fig_bars([r[0] for r in sanity_rows], [r[1] for r in sanity_rows], "test MCC", ".3f",
                        colors=[BLUE] + [ORANGE] * (len(sanity_rows) - 1))

    # ---- StockNet section
    sn_parts = ""
    if sn:
        eda = data["eda_stocknet"] or {}
        diag = eda.get("diagnostics", {})
        dnames = list(diag)
        pretty = {"majority": "Majority class", "logistic_price_5d": "Prices (5 days), logistic",
                  "tfidf_tweets_last_day (slot td-1)": "Tweets of the previous day, TF-IDF",
                  "tfidf_tweets_last_day_before_close (td-1, <16:00 NY)": "Previous-day tweets before the close",
                  "tfidf_tweets_last_day + price": "Previous-day tweets + prices",
                  "LOOKAHEAD tfidf_tweets_same_day (slot td)": "Same-day tweets (look-ahead)"}
        labs = [pretty.get(n, n) for n in dnames][::-1]
        vals = [diag[n]["test"]["auc"] or 0.5 for n in dnames][::-1]
        cols = [RED if n.startswith("LOOKAHEAD") else (GRAY if n == "majority" else ORANGE) for n in dnames][::-1]
        f_eda = _fig(height=330, margin=dict(l=230, r=40, t=20, b=50), xaxis_title="test AUC (0.5 = no signal)",
                     xaxis_range=[0.4, 0.6])
        f_eda.add_trace(go.Bar(x=vals, y=labs, orientation="h", marker=dict(color=cols, cornerradius=4),
                               text=[f"{v:.3f}" for v in vals], textposition="outside", textfont=dict(color=TEXT2, size=11),
                               cliponaxis=False, hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        f_eda.add_vline(x=0.5, line=dict(color=AXIS, width=1))
        f_eda.update_layout(xaxis=dict(showgrid=True, gridcolor=GRID), yaxis=dict(showgrid=False))
        reg = eda.get("regime", {})
        months = eda.get("test_by_month", {})
        lab_x = [f"{k} (eligible)" for k in reg] + [f"test {m}" for m in months]
        lab_y = [reg[k]["up_share_eligible"] for k in reg] + [months[m]["up_share"] for m in months]
        f_reg = fig_bars(lab_x, lab_y, "share of rises", ".0%", colors=[AQUA] * len(reg) + [BLUE] * len(months), height=320)
        f_reg.add_hline(y=0.5, line=dict(color=AXIS, width=1))
        f_reg.update_layout(yaxis_range=[0.3, 0.75])
        diag_runs = sn["train"].get("DIAG_teanet_teanetproto", {})
        f_diag = None
        if diag_runs:
            h = diag_runs[sorted(diag_runs)[0]]["history"]
            f_diag = _fig(height=340, xaxis_title="epoch", yaxis_title="test accuracy",
                          yaxis_tickformat=".0%", yaxis_range=[0.45, 0.68])
            f_diag.add_trace(_line([x["epoch"] for x in h], [x["test_accuracy"] for x in h], "TEANet, test accuracy at each epoch",
                                   BLUE, mode="lines+markers", hover="epoch %{x}: %{y:.2%}<extra></extra>"))
            best = max(h, key=lambda x: x["val_mcc"])
            f_diag.add_trace(go.Scatter(x=[best["epoch"]], y=[best["test_accuracy"]], mode="markers",
                                        name="epoch chosen on validation", marker=dict(color=ORANGE, size=13, symbol="diamond"),
                                        hovertemplate="epoch %{x}: %{y:.2%}<extra>validation choice</extra>"))
            f_diag.add_hline(y=PAPER_ACC, line=dict(color=RED, width=1.5, dash="dash"))
            f_diag.add_annotation(x=1, xref="paper", y=PAPER_ACC, text="TEANet paper 65.16 %", showarrow=False,
                                  yshift=10, xanchor="right", font=dict(color=RED, size=11))
            maj = S_sn.loc["majority", "acc"]
            f_diag.add_hline(y=maj, line=dict(color=GRAY, width=1.2, dash="dot"))
            f_diag.add_annotation(x=1, xref="paper", y=maj, text=f"majority {pct(maj)}", showarrow=False, yshift=-12,
                                  xanchor="right", font=dict(color=TEXT2, size=11))
        rows = []
        for sub, model in [("stocknet_paper", "teanet_teanetproto"), ("stocknet_stocknet", "teanet_teanetproto"),
                           ("stocknet_paper", "teanet_snproto"), ("stocknet_paper", "logistic_price")]:
            if sub in ds and model in ds[sub]["test"]:
                lab = {("stocknet_paper", "teanet_teanetproto"): "(a) TEANet protocol, eq. (11) prices",
                       ("stocknet_stocknet", "teanet_teanetproto"): "(b) TEANet protocol, StockNet prices",
                       ("stocknet_paper", "teanet_snproto"): "(c) StockNet code protocol (filtered)",
                       ("stocknet_paper", "logistic_price"): "Logistic regression on prices"}[(sub, model)]
                rows.append((lab, [r["labelled"]["mcc"] for r in ds[sub]["test"][model]]))
        f_sn = fig_seed_dots(rows, "test MCC (3,720 samples)", ref=PAPER_MCC, ref_text=f"TEANet paper {PAPER_MCC:.3f}")
        sn_tab = []
        for (sub, model), lab in {("stocknet_paper", "majority"): "Majority class",
                                  ("stocknet_paper", "logistic_price"): "Logistic regression on prices",
                                  ("stocknet_paper", "teanet_teanetproto"): "(a) TEANet protocol, eq. (11) prices",
                                  ("stocknet_stocknet", "teanet_teanetproto"): "(b) TEANet protocol, StockNet prices",
                                  ("stocknet_paper", "teanet_snproto"): "(c) StockNet code protocol (filtered)"}.items():
            if sub in ds and model in ds[sub]["test"]:
                r = summarize({model: ds[sub]["test"][model]}).iloc[0]
                sn_tab.append({"configuration": lab, "accuracy": r["acc"], "± sd": r["acc_sd"], "MCC": r["mcc"],
                               "MCC ± sd": r["mcc_sd"], "eligible subset acc.": r["el_acc"]})
        sn_tab.append({"configuration": "TEANet paper (Table 2)", "accuracy": PAPER_ACC, "± sd": np.nan, "MCC": PAPER_MCC,
                       "MCC ± sd": np.nan, "eligible subset acc.": np.nan})
        sn_tab.append({"configuration": "StockNet, as reported in TEANet's Table 2", "accuracy": STOCKNET_PUB[0], "± sd": np.nan,
                       "MCC": STOCKNET_PUB[1], "MCC ± sd": np.nan, "eligible subset acc.": np.nan})
        sn_tab.append({"configuration": "StockNet re-run by SLOT's authors (ACL18)", "accuracy": SLOT_STOCKNET_ACL18[0],
                       "± sd": np.nan, "MCC": SLOT_STOCKNET_ACL18[1], "MCC ± sd": np.nan, "eligible subset acc.": np.nan})
        f3 = lambda v: "–" if (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"
        p2 = lambda v: "–" if (isinstance(v, float) and np.isnan(v)) else pct(v, 2)
        sn_html = table(pd.DataFrame(sn_tab), {"accuracy": p2, "± sd": p2, "MCC": f3, "MCC ± sd": f3, "eligible subset acc.": p2})
        samples = eda.get("samples", {})
        diag_max = max(x["test_accuracy"] for x in h) if diag_runs else np.nan
        sn_parts = f"""
<h2 id="stocknet">4 · Faithful reproduction on the paper's own data: StockNet <small>TEANet dataset 1</small></h2>
<p class="lead">Original StockNet release and a line-by-line port of StockNet's <code>DataPipe</code> (window of trading days in
[td−4, td], tweets of the 5 previous calendar days, sign labels for auxiliary days, message vector at the stock symbol,
GloVe Twitter, 15 epochs). The sample set is <b>exactly the paper's</b>: {num(samples.get('train', {}).get('all_labelled', 0))} /
{num(samples.get('validation', {}).get('all_labelled', 0))} / {num(samples.get('test', {}).get('all_labelled', 0))} labelled samples
= 26,614 targets with 50.22 % / 49.78 % classes, TEANet's own figures.</p>
<div class="grid">
{card("What the EDA said before training", f_eda, "Transparent models fit on train, scored on the eligible test samples; red = deliberate look-ahead (same-day tweets).",
      "No transparent model finds a signal: test AUC stays between 0.45 and 0.53, even when the tweets of the target day itself are used. Reaching 65 % (MCC 0.36) would need far more than a bag of words extracts.")}
{card("The test period is not the validation period", f_reg, "Share of rises: splits (eligible samples) and test months.",
      "Validation = the Aug–Sep 2015 sell-off (47 % rises); the test opens with the October 2015 rally (67 % rises). A model selected on validation leans towards 'down' just before a bullish test month; on the eligible test subset a constant 'up' already scores 57.6 % ≈ StockNet's published 58.2 %.")}
{card("Faithful configurations against the paper", f_sn, "Test MCC of each seed (dots) and their mean (diamond); dashed: the paper's MCC.",
      "All configurations stay within ±0.07 of zero; the best seeds (0.07) match StockNet's published MCC (0.08), not TEANet's 0.36.")}
{card("Would picking the epoch on the TEST set reach 65 %?", f_diag, "Diagnostic run logging test accuracy at every epoch (never used for selection).",
      f"No: the best of 15 epochs is {pct(diag_max)}, {100 * (PAPER_ACC - diag_max):.1f} points below the paper. Even an optimistic evaluation protocol cannot explain the gap.") if f_diag is not None else ""}
</div>
<div class="card" style="margin-top:16px"><h3>StockNet results (test, 3 seeds)</h3>{sn_html}
<p class="take">With the paper's data, sample set and a faithful pipeline, TEANet reaches {pct(sn_main['acc'])} / MCC {sn_main['mcc']:.3f}
(best seeds 53.4 % / 0.07), not 65.16 % / 0.364. The gap must come from something the paper does not describe (evaluation
protocol, alignment, implementation detail); it is a discussion point for the report, not a defect of the replication.</p></div>"""

    # ---- benchmarks section
    bench_rows = []
    for sub in ["acl18_calendar", "bigdata22_calendar", "bigdata22_strict"]:
        if sub not in ds:
            continue
        s = summarize(ds[sub]["test"]).set_index("model")
        for m in ["teanet", "teanet_wo_text", "logistic_price", "majority"]:
            if m in s.index:
                bench_rows.append({"dataset": SHORT[sub], "model": MODEL_NAMES[m],
                                   "accuracy (± sd)": f"{pct(s.loc[m, 'acc'])} ± {100 * s.loc[m, 'acc_sd']:.1f}",
                                   "MCC (± sd)": f"{s.loc[m, 'mcc']:.3f} ± {s.loc[m, 'mcc_sd']:.3f}",
                                   "seeds": s.loc[m, "runs"], "test samples": s.loc[m, "n"]})
    bench_html = table(pd.DataFrame(bench_rows), {"test samples": num})
    txt_rows = []
    for sub in ["acl18_calendar", "bigdata22_calendar"]:
        if sub in ds:
            s = summarize(ds[sub]["test"]).set_index("model")
            for m in ["teanet", "teanet_wo_text"]:
                if m in s.index:
                    txt_rows.append((f"{SHORT[sub]} · {'with' if m == 'teanet' else 'without'} text", s.loc[m, "mcc_runs"]))
    f_txt = fig_seed_dots(txt_rows, "test MCC")

    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>TEANet model report</title>
<style>{CSS}{EXTRA_CSS}</style><script>{get_plotlyjs()}</script></head><body><div class="wrap">
<header><h1>TEANet replication: model results</h1>
<p class="sub">Companion of the data report (<code>eda_report.html</code>). Same model (Zhang et al., 2022), same code and
same evaluation protocol on our MT Newswires dataset, on the paper's own dataset (StockNet) and on two public tweet
benchmarks. Built only from aggregated results in <code>reports/models/</code>; no data record.</p>
<div class="kpis">{k_html}</div></header>
<nav class="toc">{toc}</nav>

<h2 id="setup">1 · Set-up</h2>
<p class="lead">TEANet as implemented in <code>src/teanews/teanet/</code> (choices: <code>MODELE.md</code>). The paper's
optimiser settings (Adam 1e-3, decay 0.96 every 100 steps, batch 32), auxiliary loss on the lag days, early stopping
on validation MCC, 3 seeds per configuration.</p>
<div class="card">{flow}</div>
<div class="grid" style="margin-top:16px">
<div class="card"><h3>Datasets and chronological splits</h3><p class="how">Labelled = movement outside the paper's ±0.5 % dead band.</p>
{table(split_df, {"labelled train": lambda v: "–" if pd.isna(v) else num(v), "labelled test": lambda v: "–" if pd.isna(v) else num(v),
                  "test up share": lambda v: "–" if pd.isna(v) else pct(v)})}</div>
<div class="card"><h3>Evaluation protocol (all models)</h3><ul class="tight">
<li><b>Accuracy and MCC</b> on labelled test samples (the paper's metrics); 95 % intervals by bootstrapping <i>dates</i>.</li>
<li><b>References</b>: majority class (MCC = 0 by construction) and logistic regression on the lagged prices.</li>
<li><b>Trading</b>: the paper's rule (Ding et al. 2020) on all test stock-days, equal weight, no costs.</li>
<li><b>Diagnostics</b> kept apart from models: same-day news (look-ahead) and test scores logged per epoch.</li>
</ul></div></div>

<h2 id="overview">2 · Overview across datasets</h2>
<p class="lead">The same model lands at chance level on every dataset, including the paper's own: MCC within ±0.04 of zero
on average, against 0.364 claimed by the paper.</p>
<div class="grid">
{card("Test MCC by dataset", fig_headline(data, "mcc"), "Dots: seeds; diamond: mean; grey tick: majority class (0); dashed: the paper's claim on StockNet.",
      "No configuration approaches the paper: the largest mean MCC is below 0.04, and seeds disagree in sign on several datasets.")}
{card("Accuracy gain over the majority class", fig_gain_vs_majority(data), "TEANet test accuracy minus the majority-class accuracy of the same test set; bars ± sd over seeds.",
      gain_text)}
</div>
<div class="card" style="margin-top:16px"><h3>Summary table (test sets, main TEANet configuration)</h3>{ov_html}</div>

<h2 id="mtn">3 · MT Newswires × US equities <small>our dataset, 2024 → Nov 2026 test</small></h2>
<p class="lead">100 US stocks, newswire headlines, 49,975 labelled test samples. The paper's settings, and a per-epoch
learning-rate decay that matches the paper's decay per epoch on our 6× larger training set.</p>
<div class="card">{mt_html}</div>
<div class="grid" style="margin-top:16px">
{card("Validation MCC during training", fig_curves(mtn["train"], ["teanet", "teanet_decay600"], "val_mcc", "validation MCC"),
      "One line per seed; early stopping keeps the best epoch.", "Validation MCC never leaves ±0.02 around zero, whatever the schedule.")}
{card("Training loss", fig_curves(mtn["train"], ["teanet", "teanet_decay600"], "train_loss", "training loss", ".3f"),
      "Target + 0.5 × auxiliary cross-entropy.", "With the paper's schedule the model barely fits the training set; with a per-epoch decay it fits it better but still does not generalise.")}
{card("Learning rate under the paper's schedule", fig_lr(mtn["train"]), "×0.96 every 100 steps (paper) against every 600 steps (per-epoch equivalent).",
      "With 3,800 steps per epoch, the paper's decay divides the rate by ~5 per epoch: learning stops after 2 epochs.")}
{card("Test accuracy by year", f_year, "TEANet (mean of 3 seeds) against the best constant prediction of each year.",
      year_text)}
{card("Trading simulation", f_sharpe, "Paper's rule on all test stock-days, equal weight, no costs; 'always long' = majority.",
      "TEANet's Sharpe is within noise of simply being long every stock.")}
{card("Look-ahead sanity check", f_sanity, "Same model fed with news of the target day itself (deliberate look-ahead, not a model).",
      "The text pipeline does extract signal when it exists (MCC 0.04–0.06, significant), so the near-zero result on the real task is not a coding error.")}
</div>
{sn_parts}

<h2 id="bench">5 · Public tweet benchmarks <small>data of the paper's type</small></h2>
<p class="lead">BigData22 (Soun et al. 2022; 2019-07 → 2020-06) and ACL18 (StockNet, SLOT copy, no timestamps); 'strict' treats
every tweet as posted after the close. Ablation W/O text as in the paper's Table 3.</p>
<div class="grid">
{card("With and without text", f_txt, "Test MCC per seed (dots) and mean (diamond).",
      "Tweets do not add signal: removing the text changes nothing beyond seed noise.")}
</div>
<div class="card" style="margin-top:16px"><h3>Benchmark results (test)</h3>{bench_html}
<p class="take">Small test sets (1,681 and 3,720 samples) give MCC intervals of about ±0.1; still no configuration beats the majority class.</p></div>

<h2 id="conclusions">6 · Conclusions</h2>
<div class="note"><ul class="tight">
<li><b>Implementation verified</b>: exact sample set of the paper on StockNet (26,614 targets, 50.22 %), working text pipeline (significant MCC with look-ahead), same protocol on every dataset.</li>
<li><b>No dataset reproduces the paper's level</b>: TEANet ≈ majority class on MT Newswires, BigData22, ACL18 and on the paper's own StockNet data ({pct(sn_main['acc']) if sn_main is not None else '–'} / {sn_main['mcc']:.3f} vs 65.16 % / 0.364). Even choosing the epoch on the test set stays below 54 %.</li>
<li><b>Consistent with independent evidence</b>: StockNet's own published 58.2 % equals the up-rate of its filtered test subset (57.6 %); SLOT's authors re-ran StockNet at 53.6 % / −0.025.</li>
<li><b>Data, not code</b>: the EDA showed beforehand that neither newswires nor tweets carry a linear next-day directional signal; the volatility (magnitude) signal is real but is not what a binary up/down classifier is scored on.</li>
<li><b>For the extension</b>: compare variants with MCC, AUC and the majority baseline, on several seeds, and keep the look-ahead sanity check; candidates in <code>RESEARCH_PROCESS.md</code> §7.</li>
</ul></div>

<h2 id="notes">7 · Method notes</h2>
<div class="note"><ul class="tight">
<li>Sources: <code>reports/models/**/metrics_*.json</code>, <code>*_training.json</code>, <code>splits.json</code>, <code>reports/stocknet/eda.json</code>; generated by <code>scripts/run_models_report.py</code>.</li>
<li>Main TEANet configuration per dataset: paper settings (MT Newswires, BigData22, ACL18); TEANet protocol with eq. (11) prices (StockNet).</li>
<li>MCC intervals: bootstrap over dates (first seed); mean ± sd over 3 seeds elsewhere. Licensed MT Newswires / S&amp;P data: aggregates only.</li>
</ul></div>
<footer>Generated {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} UTC · teanews package · TEANet: Zhang et al. (2022), Expert Systems with Applications 202, 117239.</footer>
</div><script>window.addEventListener("load",function(){{setTimeout(function(){{document.querySelectorAll(".js-plotly-plot").forEach(function(g){{Plotly.Plots.resize(g);}});}},150);}});</script></body></html>"""
    return page
