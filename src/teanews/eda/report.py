"""Self-contained HTML EDA report (Plotly, interactive hover), built from the aggregates in stats.py.

Palette: the validated reference categorical order (blue, orange, aqua, yellow, ...), thin marks,
recessive grid, one y-axis per chart. No record-level data is embedded, only aggregates.
"""
from __future__ import annotations

import datetime as dt
import html
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from .. import config as C

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GRAY = "#9c9c9c"
TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#ececec", "#c8c8c8"

_LAYOUT = dict(
    font=dict(family="Inter, -apple-system, 'Segoe UI', Roboto, sans-serif", size=12.5, color=TEXT),
    paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
    colorway=[BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED],
    margin=dict(l=64, r=24, t=36, b=52), height=360,
    hoverlabel=dict(bgcolor="#ffffff", bordercolor=AXIS, font=dict(color=TEXT, size=12)),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=TEXT2)),
    xaxis=dict(showgrid=False, linecolor=AXIS, ticks="outside", tickcolor=AXIS, zeroline=False,
               title_font=dict(color=TEXT2), tickfont=dict(color=TEXT2)),
    yaxis=dict(gridcolor=GRID, zeroline=False, linecolor=AXIS, title_font=dict(color=TEXT2),
               tickfont=dict(color=TEXT2)),
    bargap=0.22,
)


def _fig(**kw) -> go.Figure:
    f = go.Figure()
    f.update_layout(**_LAYOUT)
    f.update_layout(**kw)
    return f


def _bar(x, y, name=None, color=BLUE, orientation="v", hover=None, text=None, sep=False):
    line = dict(width=1.5, color="#ffffff") if sep else dict(width=0)
    return go.Bar(x=x, y=y, name=name, marker=dict(color=color, cornerradius=0 if sep else 4, line=line),
                  orientation=orientation, hovertemplate=hover, text=text, textposition="outside",
                  textfont=dict(color=TEXT2, size=11), cliponaxis=False)


def _line(x, y, name=None, color=BLUE, hover=None, dash=None, mode="lines"):
    return go.Scatter(x=x, y=y, name=name, mode=mode, line=dict(color=color, width=2, dash=dash),
                      marker=dict(size=8, line=dict(color="#ffffff", width=2)), hovertemplate=hover)


def pct(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{d}f} %"


def num(x):
    return f"{x:,.0f}".replace(",", " ")


# --- figures ------------------------------------------------------------------------------------
def fig_monthly(cs):
    m = cs["monthly"]
    f = _fig(barmode="stack", yaxis_title="stories per month", height=340)
    for col, color, label in [("archive", BLUE, "Raw archive (XML)"), ("live", ORANGE, "Clean delivery (Parquet)")]:
        if col in m:
            f.add_trace(_bar(m.index, m[col], label, color, hover="%{x|%b %Y}<br>%{y:,} stories<extra>" + label + "</extra>", sep=True))
    f.update_layout(bargap=0.08)
    return f


def fig_hour(cs):
    h = cs["hour"]
    f = _fig(xaxis_title="hour of release (New York time)", yaxis_title="share of stories", yaxis_tickformat=".0%")
    colors = [ORANGE if 9 <= i < 16 else BLUE for i in h.index]
    f.add_trace(go.Bar(x=h.index, y=h.values, marker=dict(color=colors, cornerradius=4),
                       hovertemplate="%{x}:00-%{x}:59<br>%{y:.1%}<extra></extra>", showlegend=False))
    return f


def fig_phase(series, title_y="share"):
    order = ["pre-open", "regular", "after-close", "non-trading day"]
    s = series.reindex(order).fillna(0)
    f = _fig(yaxis_tickformat=".0%", yaxis_title=title_y, height=300)
    f.add_trace(_bar(s.index, s.values, color=BLUE, hover="%{x}: %{y:.1%}<extra></extra>",
                     text=[pct(v) for v in s.values]))
    return f


def fig_story_type(cs):
    t = cs["story_type_year"]
    f = _fig(barmode="stack", yaxis_tickformat=".0%", yaxis_title="share of stories", height=320)
    for i, c in enumerate(t.columns):
        f.add_trace(_bar(t.index, t[c], c, [BLUE, ORANGE, AQUA, YELLOW, MAGENTA][i % 5],
                         hover="%{x}: %{y:.1%}<extra>" + c + "</extra>", sep=True))
    f.update_layout(bargap=0.3)
    return f


def fig_simple_share(s, xtitle, ytitle="share", color=BLUE, height=300):
    f = _fig(xaxis_title=xtitle, yaxis_title=ytitle, yaxis_tickformat=".0%", height=height)
    f.add_trace(_bar([str(i) for i in s.index], s.values, color=color, hover="%{x}: %{y:.1%}<extra></extra>",
                     text=[pct(v) for v in s.values]))
    return f


def fig_lorenz(cs):
    lz = cs["lorenz"]
    step = max(1, len(lz) // 400)
    lz = lz.iloc[::step]
    f = _fig(xaxis_title="share of US tickers (most-covered first)", yaxis_title="share of ticker mentions",
             xaxis_tickformat=".0%", yaxis_tickformat=".0%", height=330)
    f.add_trace(_line(lz["ticker_share"], lz["story_share"], "concentration", BLUE,
                      hover="top %{x:.1%} of tickers<br>%{y:.1%} of mentions<extra></extra>"))
    f.add_trace(_line([0, 1], [0, 1], "uniform", GRAY, dash="dot", hover="uniform<extra></extra>"))
    return f


def fig_top_tickers(s, title_x="stories mentioning the ticker"):
    s = s.iloc[::-1]
    f = _fig(height=max(320, 18 * len(s) + 80), xaxis_title=title_x, margin=dict(l=70, r=40, t=20, b=50))
    f.add_trace(_bar(s.values, s.index, orientation="h", color=BLUE, hover="%{y}: %{x:,}<extra></extra>"))
    f.update_layout(xaxis=dict(showgrid=True, gridcolor=GRID), yaxis=dict(showgrid=False))
    return f


def fig_headline_words(cs):
    h = cs["headline_words_hist"]
    f = _fig(xaxis_title="words per headline (45 = 45 or more)", yaxis_title="share of stories", yaxis_tickformat=".0%")
    f.add_trace(_bar(h.index, h.values, color=BLUE, hover="%{x} words: %{y:.2%}<extra></extra>"))
    f.add_vline(x=C.MAX_WORDS + 0.5, line=dict(color=RED, width=1.5, dash="dash"))
    f.add_annotation(x=C.MAX_WORDS + 0.5, y=float(h.max()), text="paper's cap: 40 words", showarrow=False,
                     xanchor="right", font=dict(color=TEXT2, size=11))
    return f


def fig_body_words(cs):
    b = cs["body_words_hist"]
    return fig_simple_share(b, "words per story body (after the dateline)", "share of stories", color=AQUA)


def fig_topics(cs):
    t = cs["topics_top"].iloc[::-1]
    f = _fig(height=max(320, 18 * len(t) + 80), xaxis_title="share of stories carrying the code",
             xaxis_tickformat=".0%", margin=dict(l=90, r=40, t=20, b=50))
    f.add_trace(_bar(t.values, t.index, orientation="h", color=VIOLET, hover="%{y}: %{x:.1%}<extra></extra>"))
    f.update_layout(xaxis=dict(showgrid=True, gridcolor=GRID))
    return f


def fig_categories_year(cs):
    c = cs["categories_year"]
    names = {"earnings": "Earnings / guidance", "analyst_up": "Analyst: upgrade / target up",
             "analyst_down": "Analyst: downgrade / target down", "m_and_a": "M&A", "market_wrap": "Market wrap",
             "insider_or_filing": "Insider / filing"}
    f = _fig(yaxis_tickformat=".0%", yaxis_title="share of headlines", height=360)
    for col, color in zip(names, [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN]):
        f.add_trace(_line(c.index, c[col], names[col], color, mode="lines+markers",
                          hover="%{x}: %{y:.1%}<extra>" + names[col] + "</extra>"))
    return f


def fig_ret_hist(ps):
    h = ps["ret_hist"]
    sd = ps["ret_moments"]["std"]
    x = h["mid"].values
    normal = np.exp(-0.5 * (x / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
    f = _fig(xaxis_title="daily return", yaxis_title="density (log scale)", yaxis_type="log",
             xaxis_tickformat=".0%", height=360)
    f.add_trace(go.Bar(x=x, y=h["density"], name="empirical", marker=dict(color=BLUE),
                       hovertemplate="%{x:.2%}: %{y:.2f}<extra>empirical</extra>"))
    f.add_trace(_line(x, normal, "normal, same std", ORANGE, hover="%{x:.2%}: %{y:.2f}<extra>normal</extra>"))
    for v in (C.DOWN_THRESHOLD, C.UP_THRESHOLD):
        f.add_vline(x=v, line=dict(color=TEXT2, width=1, dash="dot"))
    f.update_layout(bargap=0.02)
    return f


def fig_label_year(ps):
    t = ps["label_year"]
    f = _fig(barmode="stack", yaxis_tickformat=".0%", yaxis_title="share of stock-days", height=340)
    for col, color, label in [("down", RED, "fall (≤ -0.50 %)"), ("dropped", "#cfcfcf", "dropped (between)"),
                              ("up", BLUE, "rise (> +0.55 %)")]:
        f.add_trace(_bar(t.index, t[col], label, color, hover="%{x}: %{y:.1%}<extra>" + label + "</extra>", sep=True))
    f.update_layout(bargap=0.3)
    return f


def fig_vol(ps):
    v = ps["xs_abs_ret"].dropna()
    f = _fig(yaxis_title="mean |daily return|, 21-day average", yaxis_tickformat=".1%", height=320)
    f.add_trace(_line(v.index, v.values, "universe", BLUE, hover="%{x|%d %b %Y}: %{y:.2%}<extra></extra>"))
    f.update_layout(showlegend=False)
    return f


def fig_acf(ps):
    a = ps["acf"]
    f = _fig(xaxis_title="lag (sessions)", yaxis_title="pooled autocorrelation", height=320)
    f.add_trace(_line(a.index, a["ret"], "return", BLUE, mode="lines+markers", hover="lag %{x}: %{y:.3f}<extra>return</extra>"))
    f.add_trace(_line(a.index, a["abs_ret"], "|return|", ORANGE, mode="lines+markers", hover="lag %{x}: %{y:.3f}<extra>|return|</extra>"))
    f.add_hline(y=0, line=dict(color=AXIS, width=1))
    return f


def fig_binned(df, xtitle, ytitle, color=BLUE, fmt=".2%"):
    f = _fig(xaxis_title=xtitle, yaxis_title=ytitle, yaxis_tickformat=fmt, height=330)
    f.add_trace(go.Bar(x=df["bin"].astype(str), y=df["mean"], marker=dict(color=color, cornerradius=4),
                       error_y=dict(type="data", array=df["ci"], color=TEXT2, thickness=1.2, width=5),
                       customdata=df["n"], hovertemplate="%{x}: %{y:" + fmt + "}<br>n = %{customdata:,}<extra></extra>"))
    return f


def fig_leadlag(ls):
    s = ls["leadlag"]
    colors = [ORANGE if k == 0 else BLUE for k in s.index]
    f = _fig(xaxis_title="k (sessions): news on day t vs |abnormal return| on day t+k",
             yaxis_title="Spearman correlation", height=330)
    f.add_trace(go.Bar(x=s.index, y=s.values, marker=dict(color=colors, cornerradius=4),
                       hovertemplate="k = %{x}: %{y:.3f}<extra></extra>"))
    return f


def fig_car(ls):
    c = ls["car"]
    names = {"analyst_up": "Analyst: upgrade / target up", "analyst_down": "Analyst: downgrade / target down",
             "earnings": "Earnings / guidance", "m_and_a": "M&A"}
    f = _fig(xaxis_title="sessions relative to the news slot (0 = first close after release)",
             yaxis_title="cumulative abnormal return", yaxis_tickformat=".1%", height=360)
    for col, color in zip(names, [BLUE, RED, AQUA, YELLOW]):
        f.add_trace(_line(c.index, c[col], f"{names[col]} (n = {num(ls['n_events_' + col])})", color,
                          mode="lines+markers", hover="day %{x}: %{y:.2%}<extra>" + names[col] + "</extra>"))
    f.add_vline(x=-0.5, line=dict(color=AXIS, width=1, dash="dot"))
    f.add_hline(y=0, line=dict(color=AXIS, width=1))
    return f


def fig_tone(ls):
    t = ls["tone_next"]
    f = _fig(xaxis_title="tone of the stock's headlines known at the previous close",
             yaxis_title="next-session abnormal return", yaxis_tickformat=".2%", height=330)
    f.add_trace(go.Bar(x=t["tone"], y=t["abn_ret_mean"], marker=dict(color=[RED, GRAY, BLUE], cornerradius=4),
                       error_y=dict(type="data", array=t["abn_ret_ci"], color=TEXT2, thickness=1.2, width=5),
                       customdata=np.stack([t["n"], t["p_up"]], axis=1),
                       hovertemplate="%{x}: %{y:.3%}<br>n = %{customdata[0]:,}<br>P(rise | labelled) = %{customdata[1]:.1%}<extra></extra>"))
    f.add_hline(y=0, line=dict(color=AXIS, width=1))
    return f


def fig_lag_text_year(ls):
    s = ls["lag_text_year"]
    f = _fig(yaxis_tickformat=".0%", yaxis_title="share of labelled samples", height=300, yaxis_range=[0, 1.05])
    f.add_trace(_bar(s.index, s.values, color=AQUA, hover="%{x}: %{y:.1%}<extra></extra>",
                     text=[pct(v, 0) for v in s.values]))
    return f


# --- page ---------------------------------------------------------------------------------------
CSS = """
:root{--bg:#f7f7f5;--card:#ffffff;--text:#191919;--text2:#666666;--line:#e4e4e0;--accent:#257de0;--warn:#b25b00}
*{box-sizing:border-box}html{background:var(--bg)}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.6 Inter,-apple-system,'Segoe UI',Roboto,sans-serif}
.wrap{max-width:1120px;margin:0 auto;padding:40px 24px 80px}
header h1{font-size:30px;line-height:1.2;margin:0 0 6px;letter-spacing:-.01em}
header p.sub{color:var(--text2);margin:0 0 18px;max-width:820px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:22px 0 8px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.kpi b{display:block;font-size:24px;font-weight:650;letter-spacing:-.01em}.kpi span{color:var(--text2);font-size:13px}
nav.toc{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 18px;margin:22px 0}
nav.toc a{color:var(--accent);text-decoration:none;margin-right:16px;white-space:nowrap;font-size:14px}
h2{font-size:22px;margin:44px 0 6px;padding-top:8px;border-top:1px solid var(--line)}
h2 small{color:var(--text2);font-weight:400;font-size:14px;margin-left:8px}
p.lead{color:var(--text2);max-width:860px;margin:4px 0 14px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(480px,1fr));gap:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 16px 10px;min-width:0}
.card h3{font-size:15px;margin:0 0 2px}.card .how{color:var(--text2);font-size:13px;margin:0 0 6px}
.card .take{font-size:13.5px;margin:8px 0 4px;padding:8px 10px;background:#f3f7fd;border-left:3px solid var(--accent);border-radius:4px}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right}th:first-child,td:first-child{text-align:left}
th{color:var(--text2);font-weight:600;background:#fafaf8}
details{margin:8px 0}summary{cursor:pointer;color:var(--accent);font-size:14px}
.note{font-size:13.5px;color:var(--text2);background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px}
.callout{background:#fff8ec;border:1px solid #f2d6a6;border-radius:10px;padding:12px 16px;font-size:14px}
ul.tight li{margin:4px 0}
footer{margin-top:48px;color:var(--text2);font-size:12.5px}
@media (max-width:640px){.wrap{padding:24px 16px 60px}.grid{grid-template-columns:1fr}header h1{font-size:24px}}
"""


def _plot(fig: go.Figure) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"displaylogo": False, "responsive": True,
                                                                         "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


def card(title: str, fig: go.Figure | None = None, how: str = "", take: str = "", body: str = "") -> str:
    return (f'<div class="card"><h3>{html.escape(title)}</h3>'
            + (f'<p class="how">{how}</p>' if how else "")
            + (_plot(fig) if fig is not None else "") + body
            + (f'<p class="take">{take}</p>' if take else "") + "</div>")


def table(df: pd.DataFrame, fmt: dict | None = None) -> str:
    """HTML table; numeric columns right-aligned, text columns left-aligned."""
    numeric = {c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])}
    d = df.copy()
    for c, f in (fmt or {}).items():
        if c in d:
            d[c] = d[c].map(f)
    al = lambda c: "right" if c in numeric else "left"
    head = "".join(f'<th style="text-align:{al(c)}">{html.escape(str(c))}</th>' for c in d.columns)
    rows = "".join("<tr>" + "".join(f'<td style="text-align:{al(c)}">{html.escape(str(v))}</td>' for c, v in zip(d.columns, r))
                   + "</tr>" for r in d.itertuples(index=False))
    return f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"


def render(cs: dict, ps: dict, ls: dict, splits: pd.DataFrame, meta: dict, notes: dict) -> str:
    n = notes
    kpis = [
        (num(cs["n_stories"]), "MT Newswires stories (first publications)"),
        (f"{cs['first'][:4]} → {cs['last'][:4]}", f"news sample: {cs['first'][:10]} → {cs['last'][:10]} (UTC)"),
        (num(cs["n_us_tickers"]), "distinct US tickers mentioned"),
        (str(int(list(ps["universe_funnel"].values())[-1])), "stocks in the universe"),
        (num(ps["n_labelled"]), "labelled stock-days (paper thresholds)"),
        (pct(ps["label_share"].get("dropped", np.nan)), "stock-days dropped by the ±0.5 % filter"),
    ]
    k_html = "".join(f'<div class="kpi"><b>{a}</b><span>{b}</span></div>' for a, b in kpis)
    toc = "".join(f'<a href="#{i}">{t}</a>' for i, t in [("data", "1 · Data"), ("news", "2 · News corpus"),
                                                          ("prices", "3 · Universe & prices"), ("links", "4 · News ↔ prices"),
                                                          ("implications", "5 · Implications"), ("method", "6 · Method notes")])
    src_rows = pd.DataFrame([
        ["MT Newswires raw archive", "maqi-newswires/archive/noam-archive.zip", "2016-01-01 → 2026-07-10",
         num(cs["n_by_source"].get("archive", 0)) + " revisions", "XML in daily zips, ReleaseTime in New York time, no ISIN"],
        ["MT Newswires clean delivery", f"newswires/stories + story_tickers, delivery {C.LIVE_DELIVERY}",
         "2026-07-07 → 2026-11-20", num(cs["n_by_source"].get("live", 0)) + " revisions", "Parquet, UTC, read with maqi_data"],
        ["Daily prices (OHLCV)", "maqi_data.read('ohlcv-daily'), S&P Global Compustat", f"{meta['px_first']} → {meta['px_last']}",
         num(meta["px_rows"]) + " stock-days (universe)", "split-adjusted close (adj_factor); dividends not included"],
    ], columns=["Source", "Access", "Coverage", "Volume", "Notes"])

    parts = [f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>TEANet EDA report</title>
<style>{CSS}</style><script>{get_plotlyjs()}</script></head><body><div class="wrap">
<header><h1>MT Newswires × US equities: exploratory data analysis</h1>
<p class="sub">Data preparation for replicating Zhang et al. (2022), <i>Transformer-based attention network for stock
movement prediction</i> (TEANet), with financial newswire stories instead of tweets and a 2016–2026 sample instead of
2014–2015. Every figure is an aggregate computed inside the MaQI working environment; no vendor record is shown.</p>
<div class="kpis">{k_html}</div></header>
<nav class="toc">{toc}</nav>

<h2 id="data">1 · Data and construction</h2>
<p class="lead">{n.get('data', '')}</p>
<div class="card">{table(src_rows)}</div>
<div class="grid" style="margin-top:16px">
{card("Story volume per month", fig_monthly(cs), "Stacked: raw archive and clean delivery. Overlap 7–10 July 2026 removed on (transmission_id, revision_id).", n.get('monthly', ''))}
</div>

<h2 id="news">2 · The news corpus <small>all MT Newswires stories</small></h2>
<p class="lead">{n.get('news', '')}</p>
<div class="grid">
{card("When stories are released", fig_hour(cs), "Share of stories by New York hour; orange = hours overlapping the regular session.", n.get('hour', ''))}
{card("Release phase relative to the NYSE session", fig_phase(cs["phase"]), "Phase of the release on its New York calendar day.", n.get('phase', ''))}
{card("Vendor story type by year", fig_story_type(cs), "StoryType field of the feed.", n.get('story_type', ''))}
{card("Tickers per story", fig_simple_share(cs["tickers_per_story"], "number of tickers tagged on the story"), "Share of stories by number of tagged tickers (all venues).", n.get('tickers', ''))}
{card("Coverage concentration across US tickers", fig_lorenz(cs), "Cumulative share of US ticker mentions against the share of tickers, most-covered first.", n.get('lorenz', ''))}
{card("Most-tagged US tickers: all stories", fig_top_tickers(cs["top_tickers"]), "Number of stories tagging the ticker, 2016–2026, including market wraps.", n.get('top', ''))}
{card("Most-covered US tickers: focused stories", fig_top_tickers(cs["top_tickers_focused"], "focused stories (≤ 3 tickers)"), "Same count restricted to stories tagging at most three tickers.", n.get('top_focused', ''))}
{card("Headline length", fig_headline_words(cs), "Words per headline; the dashed line is the paper's 40-word cap per message.", n.get('headline', ''))}
{card("Body length", fig_body_words(cs), "Words per story body, after removing the dateline.", n.get('body', ''))}
{card("Most frequent vendor topic codes", fig_topics(cs), "Share of stories carrying each Metadata code.", n.get('topics', ''))}
{card("Headline categories over time", fig_categories_year(cs), "Transparent regular expressions on headlines (src/teanews/text.py).", n.get('categories', ''))}
</div>

<h2 id="prices">3 · Universe and prices</h2>
<p class="lead">{n.get('prices', '')}</p>
<div class="grid">
{card("Universe selection", None, "From the most-covered US tickers to the modelling universe.",
      n.get('funnel', ''), table(pd.DataFrame(list(ps['universe_funnel'].items()), columns=['step', 'tickers'])))}
{card("Distribution of daily returns", fig_ret_hist(ps), "Universe stock-days, clipped at ±10 %; dotted lines: the paper's −0.50 % / +0.55 % thresholds.", n.get('ret_hist', ''))}
{card("The paper's labels by year", fig_label_year(ps), "Rise if return > +0.55 %, fall if ≤ −0.50 %, otherwise the stock-day is dropped.", n.get('labels', ''))}
{card("Market turbulence", fig_vol(ps), "Cross-sectional mean of |daily return| in the universe, 21-session moving average.", n.get('vol', ''))}
{card("Return and volatility persistence", fig_acf(ps), "Pooled autocorrelation of returns and absolute returns across universe stocks.", n.get('acf', ''))}
</div>
<details><summary>Universe: {int(list(ps['universe_funnel'].values())[-1])} stocks with coverage statistics (TPCI 0 = common share, F = ADR)</summary>
<div class="card">{table(ps['universe_table'], {'price_coverage': lambda v: pct(v), 'n_stories': num, 'n_focused_stories': num, 'n_focused_days': num})}</div></details>
<details><summary>Most-covered tickers excluded from the universe (and why)</summary>
<div class="card">{table(ps['excluded_top'], {'price_coverage': lambda v: pct(v), 'n_focused_stories': num})}<p class="how">{n.get('excluded', '')}</p></div></details>

<h2 id="links">4 · News and price movements</h2>
<p class="lead">{n.get('links', '')}</p>
<div class="grid">
{card("Stories per stock-day", fig_simple_share(ls["n_news_dist"], "stories in the stock's slot (universe stock-days)", color=AQUA), "Distribution of the number of stories per stock and session slot.", n.get('n_news', ''))}
{card("Text available in the 5-day window", fig_lag_text_year(ls), "Share of labelled samples whose 5 lag slots contain at least one story about the stock.", n.get('lag_text', ''))}
{card("Same-day reaction: |abnormal return| by news count", fig_binned(ls["abs_abn_by_news"], "stories in the slot of day t", "mean |abnormal return| on day t"), "Abnormal = stock return minus the universe equal-weighted mean; bars ±95 % CI.", n.get('abs_same', ''))}
{card("Next-day: |abnormal return| by previous-day news count", fig_binned(ls["abs_abn_by_prev_news"], "stories in the slot of day t−1", "mean |abnormal return| on day t", color=ORANGE), "Only news known at the previous close: a usable, look-ahead-free signal.", n.get('abs_prev', ''))}
{card("Lead–lag between news and price moves", fig_leadlag(ls), "Pooled Spearman correlation; k < 0: price moves precede news, k > 0: news precedes moves.", n.get('leadlag', ''))}
{card("Event study by headline category", fig_car(ls), "Mean cumulative abnormal return from day −5; day 0 is the slot of the story.", n.get('car', ''))}
{card("Headline tone and the next session", fig_tone(ls), "Lexicon tone of the stock's headlines in the previous slot; bars ±95 % CI.", n.get('tone', ''))}
</div>
<div class="card" style="margin-top:16px"><h3>Proposed chronological split</h3><p class="how">Labelled samples per split (the paper also splits by time).</p>
{table(splits, {'up_share': lambda v: pct(v), 'with_lag_news': lambda v: pct(v), 'samples': num, 'in_feed_gap': num})}
<p class="take">{n.get('splits', '')}</p></div>

<h2 id="implications">5 · Implications for the TEANet replication</h2>
<div class="note">{n.get('implications', '')}</div>

<h2 id="method">6 · Method notes and caveats</h2>
<div class="note">{n.get('method', '')}</div>
<footer>Generated {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} UTC by scripts/run_eda.py · teanews package ·
Licensed sources (MT Newswires, S&P Global): aggregates only, internal teaching and research use.</footer>
</div></body></html>"""]
    return "".join(parts)


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, pd.Series):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, pd.DataFrame):
        return json.loads(o.to_json(orient="split", date_format="iso"))
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (pd.Timestamp, dt.date)):
        return str(o)
    return o
