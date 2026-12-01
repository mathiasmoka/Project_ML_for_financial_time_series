# Research process: TEANet on MT Newswires

This is the hand-over document. Anyone who continues the project should be able to start from this
file alone, whether a group member or an AI agent. **Update it at the end of every work session.**
Add the decision log entry, the new findings, and the next steps. Dates are absolute.

- [1. Goal and deliverables](#1-goal-and-deliverables)
- [2. The paper in one page](#2-the-paper-in-one-page)
- [3. Our setting: what changes](#3-our-setting-what-changes)
- [4. Data: sources, access, construction](#4-data-sources-access-construction)
- [5. EDA findings](#5-eda-findings)
- [6. Decision log](#6-decision-log)
- [7. Next steps: modelling plan](#7-next-steps-modelling-plan)
- [8. Open questions and risks](#8-open-questions-and-risks)
- [9. How to work on this project (people and AI agents)](#9-how-to-work-on-this-project-people-and-ai-agents)

---

## 1. Goal and deliverables

The course validation (`docs/MLFinancialTimeSeries_MaQI_validation_2026.pdf`) asks for this:
- Read, understand and discuss **Zhang et al. (2022), TEANet** (topic 1.3 of the list).
- Illustrate its results by implementing the algorithm:
  - **(a) on a different dataset**;
  - **(b) with one key modelling choice changed** (a tuning parameter, the cost function or a constraint).
- **Report** of at most 10 pages (appendices and code excluded), plus **slides**. Reports or Jupyter
  notebooks and slides are due **15 Dec 2026**; the **oral defence** is by **19 Dec 2026**.

## 2. The paper in one page

**Task.** Binary prediction of the movement of stock *s* on target trading day *td*:
`y = 1(pc_td > pc_{td−1})`, where `pc` is the adjusted close. The inputs are the texts and prices
of a **lag window of 5 calendar days** before *td*; non-trading days are ignored.

**Preprocessing (§5.4).**
- Thresholds: a movement ≤ −0.5 % is labelled 0 and a movement > +0.55 % is labelled 1. Samples in
  between are **removed**: 38.72 % of the targets in dataset 1, which leaves 26,614 targets with
  49.78 % / 50.22 % balance.
- The split is **chronological** (train / validation / test). Dataset 1 is StockNet: 88 stocks with
  tweets; train 2014-01-01 → 2015-08-01, validation → 2015-10-01, test → 2016-01-01.
- The other datasets are: 2 (47 stocks with tweets, 2017), 3 (10 stocks with news headlines,
  2018) and 4 (DJIA top-25 headlines, 2008–2016).

**Architecture (§4, Fig. 3–7).**
1. **Text feature extractor.** Each message is a sequence of GloVe-50 word embeddings, with at
   most 40 words per message and at most 30 messages per day. It goes through a **Transformer
   encoder**: multi-head self-attention with h = 5 heads and d_k = d_v = 10 (d_model = 50), then a
   feed-forward network (ReLU), with residual connections and layer norm. There is **no positional
   encoding**; instead, the position of the stock symbol is marked in the text.
2. **Message attention per day** (eq. 8–9). `u = softmax(w_uᵀ tanh(W_m M))` and `c = M uᵀ`
   produce one corpus vector per day.
3. **Price features** (eq. 10–11). `p_a = [pc, ph, pl]_td / pc_{td−1} − 1`.
4. **Concatenation** (eq. 12). `x = [c, p_a]` for each lag day; this goes into an **LSTM** over the
   lag days.
5. **Temporal attention** (eq. 19–22). `d_t = tanh(W_d[x, h_t] + b_d)`, with an *information
   score* `v'_i = w_iᵀ tanh(W_{d,i} D)` and a *dependency score* `v'_m = d_Tᵀ tanh(W_{d,m} D)`,
   combined as `v = softmax(v'_i ⊙ v'_m)`.
6. **Outputs** (eq. 23–24). There are auxiliary predictions `z_t` for the lag days and a final
   prediction `z_T = softmax(W_T[Z vᵀ, d_T] + b_T)`. This is the "objective-level temporal
   auxiliary" strategy, which follows StockNet.

**Training.** Batch size 32, Adam with learning rate 0.001, decay rate 0.96 every 100 steps,
TensorFlow 1.14.

**Metrics.** Accuracy and the Matthews correlation coefficient (MCC). The paper calls 56 %
accuracy "satisfactory". It also runs a trading simulation and an ablation of inputs and
components.

**Baselines in the paper.** ARIMA, TSLDA, HAN, CH-RNN, StockNet, Adv-LSTM and CapTE.

## 3. Our setting: what changes

| | Paper (dataset 1) | Us |
|---|---|---|
| Text | Tweets (StockNet) | **MT Newswires** financial wire stories (headline + lead) |
| Market | 88 US large caps (ADRs included) | **100 US common shares and ADRs most covered by focused news**, with complete prices |
| Period | 2014–2015 | **2016-01 → 2026-11** (the COVID crash and the 2022 bear market are inside the sample) |
| Prices | Yahoo adjusted close (splits and dividends) | Compustat `ohlcv-daily`, split-adjusted only |
| Lag window | 5 calendar days, tweets grouped by calendar day | 5 **trading-session slots**, point-in-time (see §4.3) |
| Key modelling change | n/a | **to be decided**; candidates are in §7 |

This satisfies requirement (a), a different dataset, on two counts: a different text source and a
different period.

## 4. Data: sources, access, construction

### 4.1 Access (MaQI platform)

- The licensed data may be read **only inside a working environment**: the MaQI platform
  JupyterLab or Colab. **Never on a laptop.** Only aggregates and figures may leave. See the
  README and <https://maqi.ai.msct.fr/handbook/getting-started/data/auth/>.
- Our server is `https://stu-stargazer.maqi.ai.msct.fr` (project `maqi-students`). The kernel
  `env_stu_stargazer` runs Python 3.12 and includes `maqi_data` 0.1.0.
- Wasabi credentials are injected automatically: they last 12 h, are renewed, and only work
  from that server.
- Our code lives on the platform in `~/maqi-teanet/`. Because `~/maqi-*/src` is on `PYTHONPATH`,
  `import teanews` works there.
- The cache is `~/.cache/teanet/`, which is **private**. `maqi_data.cache.directory()` resolves to
  `/home/users/.shared/cache/maqi/...`, a folder **shared** between users, so we do not use it.

### 4.2 Facts established about the sources (2026-11-30)

**MT Newswires: clean delivery `20261120130713`**
- 111,237 story revisions, 7 Jul → 20 Nov 2026.
- 152,178 ticker links; only 27 % of links have an ISIN.
- `release_time` is UTC (converted from New York time by MaQI).
- `metadata` is JSON: `{"metadata": {"tag": "Metadata", "text": "<codes separated by newlines>"}, "unknown": [...], "unpaired_isin": [...]}`.
- `story_type` takes the values `Extended-Hours` and `Regular-Session`.

**MT Newswires: raw archive `noam-archive.zip`**
- 1.9 GB containing 3,210 daily zips, 2016-01-01 → 2026-07-10, with about 200–265 k stories per
  year.
- The XML **does** carry `ReleaseTime`, `TransmissionID`, `RevisionID` and `Retract` as attributes
  of `<Document>`. This contradicts `docs/news-data-access/mtn_research/README.md`.
- There is no `<ISIN>`. US tickers have no suffix; foreign tickers have a venue suffix (`.TO`,
  `.L`, `.F`…).
- 0 unparseable documents.
- The archive IDs match the clean-delivery IDs: 100 % of the IDs from the 2026-07-08 archive are
  found in the clean delivery. The overlap is removed on `(transmission_id, revision_id)`.
- The full archive parses in about 4.5 min on the platform (about 25 s per year).

**MT Newswires: APAC–EMEA archive** (`apac-emea-archive.zip`, 614 MB). We do not use it; it covers
other regions.

- **Feed hole.** The clean delivery has **no story at all between 2026-10-02 06:35 UTC and
  2026-10-26 23:55 UTC** (24.7 days). It is recorded in `config.NEWS_GAPS_UTC`; the panel flags the
  affected rows `news_missing` (slot inside the hole) and `gap_in_lag` (lag window touches it).
- **Volume.** The live feed carries more stories per week (5–10k) than the archive did (about
  4k), and its Extended-Hours share is 76 % in 2026. Expect a level shift in news counts at
  2026-07.
- **ETFs.** The most-tagged US "tickers" are ETFs (USO, UNG, IEF, SHY, …), attached to commodity
  and rates wraps.
- **Wraps.** 21 % of stories tag 2 or more tickers. Wraps and lists tagging 6 or more tickers make
  up 23.5 % of universe messages.

**Compustat `ohlcv-daily`** (snapshot 20261114)
- Data runs to 2026-11-13.
- Columns: `gvkey, iid, ticker, date, open, high, low, close, volume, adj_factor, currency, shares_outstanding, year, month`.
- `ticker` is the **current** ticker.
- `maqi.read("ohlcv-daily", tickers=[...])` takes more than 10 min for 400 tickers; it seems to
  work ticker by ticker. **Use `maqi.spglobal.scan("ohlcv-daily", start, end)` with a Polars
  `is_in` filter instead:** 55 s for 400 tickers × 11 years, about 1.06 M rows.

**Compustat security master** (`maqi.read("security-master")`, 78,137 securities, 1.7 s)
- Columns: `GVKEY, IID, IBTIC, TIC, ISIN, SEDOL, EXCHG, EXCNTRY, SECSTAT, DSCI, TPCI, DLDTEI, DLRSNI, EPF`.
- Issue type `TPCI`: `0` is a common or ordinary share (53k), `%` an ETF (10k) and `F` an ADR
  (3k). The other codes are units, warrants, preferreds, funds and so on.

### 4.3 Construction (`src/teanews/dataset.py`, run by `scripts/build_data.py`)

1. **Stories.** The archive and the clean delivery are concatenated and deduplicated. One row is
   kept per story (`first_publications`): retracted transmissions are dropped and the first
   revision is kept, so later corrections cannot leak.
2. **Ticker links.** These are story × ticker pairs. `is_us` is true when the ticker has no
   suffix or a one-letter share-class suffix.
3. **Candidates.** The 400 US tickers that are common shares or ADRs (security-master `TPCI` in
   {0, F}) with the most *focused* stories (≤ 3 tickers, `config.FOCUSED_MAX_TICKERS`). We load
   their prices.
4. **Calendar.** NYSE sessions are the days on which at least 80 % of the candidates trade. The
   close is 16:00 New York, or 13:00 on the day after Thanksgiving, 24 Dec and 3 Jul.
5. **Slot.** Each story's slot is the first session whose close is *strictly after* its release.
   The information set at the close of `td−1` is every story with slot ≤ `td−1`. The lag window
   is the 5 slots `td−5 … td−1`.
6. **Universe.** Candidates qualify if they
   - are a common share or ADR,
   - have price coverage ≥ 95 % of sessions, and
   - have focused news in at least 10 of the 11 calendar years. This filter removes tickers renamed
     during the sample, such as META, which was FB before 2022, because their news history is
     split across two symbols.

   One share class is kept per gvkey (GOOG, not GOOGL). The qualifying candidates are ranked by
   number of distinct focused-news days, and the **top 100** form the universe: 343 candidates are
   eligible; 93 US companies and 7 ADRs are kept.
7. **Messages.** Universe links are joined with the headline, body lead (600 characters), slot,
   release phase, headline categories and lexicon tone.
8. **Panel.** A grid of universe × sessions with: return, the paper's price features and label,
   the equal-weighted universe return, the abnormal return, news counts in the slot (all and
   focused) and in the lag window, category counts, tone, the feed-hole flags
   (`news_missing`, `gap_in_lag`) and next-day targets for the EDA. Size: 273,300 rows ×
   32 columns.

## 5. EDA findings

*(The full report is `reports/eda_report.html`; the numbers are in `reports/eda_stats.json`. The
narrative lives in `src/teanews/eda/notes.py`. Run of 2026-11-30.)*

**Corpus**
- 2,450,831 stories (first publications), 2016-01-01 → 2026-11-20: 210–265k a year, median
  18.8k a month, peak in April 2020.
- Release timing: 40 % before the open, 36 % during the session, 24 % after the close, 0.8 % on
  non-trading days. The hourly peak is 16:00 New York.
- 79 % of stories tag exactly one ticker. Coverage is very concentrated: the top 1 % of US tickers
  hold 29 % of mentions.
- Headlines: median 12 words, 99th percentile 25, so **the 40-word cap never binds**. Bodies:
  median 81 words.
- By headline regex, about 23 % of headlines concern earnings or guidance and about 6 % analyst
  actions, the latter rising over time.

**Prices and labels (universe)**
- 273k stock-days with a return. Daily standard deviation 2.2 %, excess kurtosis 21.7.
- Paper's thresholds: **30.1 % of stock-days dropped** (the paper: 38.7 %). Labelled rises:
  **51.6 %** (the paper: 50.2 %). That leaves **190,840 labelled samples**.
- The dropped share depends on the regime: 43.6 % in 2017 against 21.6 % in 2020 and 2022.
  Fixed thresholds interact with volatility.
- Returns are serially uncorrelated (|ρ| < 0.05). |returns| are persistent (ρ ≈ 0.25 at lag 1,
  0.19 at lag 10). P(rise | rise) = 50.4 %, P(rise | fall) = 52.3 %.
- Turbulence (mean |r|, 21-day average) ranges from 0.8 % (April 2017) to 6.4 % (April 2020).

**News ↔ prices**
- 46 % of stock-days have at least one story in their slot (median 2, 99th percentile 16). The
  30-message cap binds on 0.1 % of days.
- **86 % of labelled samples have text in the 5-slot window** (median 3 stories).
- Same-day mean |abnormal return|: 1.1 % with no news, 2.6 % with 8–15 stories, 5.5 % with 16 or
  more. With previous-day news it is still 1.2 % → 1.9 %, a *magnitude* signal.
- Lead–lag (Spearman of news count against |abnormal return| at t+k): 0.10 at k = 0, 0.06 at
  k = −1, 0.05 at k = +1. Moves also cause news.
- Analyst up/down headlines: cumulative abnormal return of about ±2 %, of which about ±1 % comes
  **before** the slot (reaction to earnings jumps). There is no drift afterwards.
- **Lexicon tone of the previous slot has no next-day directional power** (P(rise) about 51 % in
  every tone bin). Same-slot tone lines up strongly with the same-day move (−0.40 % against
  +0.35 %).
- Splits: train 2016–2022 has 121.9k samples, validation 2023 17.3k, test 2024 → 2026-11 51.6k.
  The up share is 51.5–52.1 % in every split.

**Take-aways for modelling.** The task is hard: there is no linear directional signal in lagged
returns or in simple tone. Text carries a magnitude and volatility signal and partly describes
past moves. Baselines must be strong (price-only and text-ablated), and MCC must be reported.

## 6. Decision log

| Date | Decision | Why |
|---|---|---|
| 2026-11-30 | All data work runs on the MaQI platform. The repo holds code and aggregates only. | MaQI licence policy: data never leaves the working environment, and platform keys only work there. |
| 2026-11-30 | News = raw NA archive (2016 → 2026-07-10) + clean delivery (→ 2026-11-20). | The clean delivery alone covers only 4.5 months, too short for a deep model. The archive gives 10.9 years. |
| 2026-11-30 | Prices = Compustat `ohlcv-daily`, split-adjusted close; no dividends. | This is the only daily equity price source available. A total-return alternative, the "functional daily equity panel", is not explored yet. |
| 2026-11-30 | Point-in-time slot rule (close-based) instead of calendar-day grouping. | It avoids look-ahead: news released after the close cannot help predict that day's close. |
| 2026-11-30 | Universe = top 100 by news days with ≥ 95 % price coverage and news in ≥ 10 of 11 years. | Mirrors the paper's "most discussed large caps" (88 stocks) and protects against ticker-change gaps. |
| 2026-11-30 | Keep the paper's −0.5 % / +0.55 % thresholds as the baseline labelling. | Faithful replication first; a threshold change is one candidate for the "modified choice". |
| 2026-11-30 | Private cache `~/.cache/teanet`, not `maqi_data.cache`. | `maqi_data.cache` resolves to a folder shared between users. |
| 2026-11-30 | Chronological split: train 2016–2022, validation 2023, test 2024 → 2026-11. | Same principle as the paper (a time split). The test period includes the 2025–2026 regime. |
| 2026-11-30 | Universe restricted to common shares and ADRs (TPCI 0/F) and ranked by **focused** news days (≤ 3 tickers per story); one class per company. | The first version was 35 % ETFs (SPY, USO, XLF…) and favoured Indian ADRs that appear in multi-ticker wraps. StockNet has stocks and ADRs, no ETFs. |
| 2026-11-30 | Flag the 2026-10-02 → 2026-10-26 clean-feed hole (`news_missing`, `gap_in_lag`) and exclude it from news statistics. | A missing period is not "no news". |
| 2026-11-30 | Prices read with `maqi.spglobal.scan` (Polars) instead of `maqi.read`. | 55 s against more than 10 min for 400 tickers. |
| 2026-12-01 | Split by target date: train 2016–2022, validation 2023, test 2024 → 2026-11-13. No embargo. | Same principle as the paper. Targets are one day ahead, so a window reaching into the previous split only uses past information. |
| 2026-12-01 | Keep samples without text (13 %): the day's text vector is zero. Report metrics with and without text. | The paper does not drop them (it notes that quality falls without text). Dropping them would select on news activity. |
| 2026-12-01 | Trading simulation on **all** samples; accuracy and MCC on labelled samples only. | The ±0.5 % dead band is unknown at prediction time, so trading only labelled days would be look-ahead. |
| 2026-12-01 | Bootstrap CIs resample **dates**, not stock-days. | Stocks are correlated on a given day. |
| 2026-12-01 | Loss: StockNet's objective-level auxiliary loss, CE(target) + 0.5 · Σ v_t CE(aux_t), with unlabelled auxiliary days masked. | The paper does not state its loss; TEANet follows StockNet's auxiliary strategy. |
| 2026-12-01 | At most 8 epochs; keep the best validation MCC, patience 3. GloVe frozen. Gradient clipping at 5. Message vector = masked mean over words. One encoder layer, FFN 200, dropout 0.1, LSTM and attention size 100. | None of these is given in the paper. Values follow StockNet and Transformer conventions; see `MODELE.md`. |
| 2026-12-01 | 3 seeds per neural model; report mean ± sd. | DL results on noisy targets vary with the seed. |
| 2026-12-01 | Add a look-ahead **sanity check** (same-day text, runs named `SANITY_*`, reported separately). | It separates "no signal in the data" from "the pipeline cannot learn". |
| 2026-12-01 | `.gitignore`: `/models/`, anchored to the root. | The previous `models/` rule also hid `reports/models/`. |
| 2026-12-01 | Add public tweet benchmarks (BigData22, ACL18/StockNet) as a pluggable dataset module; `mtn` stays the default. | Tests whether data of the paper's type helps, and whether the paper's own dataset reproduces. The pipeline is enriched, not replaced (user request). |
| 2026-12-01 | BigData22 split: train 2019-07-05 → 2020-03-31, validation 2020-04, test 2020-05 → 2020-06. ACL18: the paper's dates. | SLOT does not publish its BigData22 dates. Our test size (1,681) is close to the public HF test split (1,472). |
| 2026-12-01 | Tweets have no timestamps: `calendar` rule (literature) by default, `strict` rule as a robustness check. | It measures how much of a result comes from after-close tweets (here: none). |
| 2026-12-01 | External runs: at most 15 epochs, patience 5. | Small datasets with noisy validation; text runs take about 4 min per epoch on CPU. |
| 2026-12-01 | Reproduce on the ORIGINAL StockNet release with an exact port of StockNet's `DataPipe`. | User instruction: assume the paper is right and reproduce its pipeline on its own data. The SLOT copy lacks timestamps and the preprocessed tokens. |
| 2026-12-01 | Evaluate on all 3,720 labelled test samples (TEANet's set). Also report the StockNet-eligible subset (1,074). | The counts (26,614; 50.22 %) prove that TEANet used all labelled samples. |
| 2026-12-01 | Add `--log-test`, a diagnostic that logs test scores per epoch; runs named `DIAG_*` and kept out of comparisons. | Measures the best case of selecting the epoch on test, a common source of inflated results. |

## 7. Modelling: status and next steps

All implementation choices are recorded in **`MODELE.md`**: what the paper fixes, what it leaves
open and what we chose, and where we adapt.

**Done (2026-12-01).**
1. **Split and sample index** (`splits.py`, `scripts/make_splits.py`). A sample is a (stock,
   target day) pair with 5 valid lag sessions, excluding samples whose window touches the October
   2026 feed hole. Samples without text are kept.

   | Split | Period | All samples | Labelled | Up share | With text |
   |---|---|---|---|---|---|
   | train | 2016-01 → 2022-12 | 175,600 | 121,509 | 51.5 % | 86 % |
   | validation | 2023 | 25,000 | 17,299 | 52.1 % | 83 % |
   | test | 2024-01 → 2026-11-13 | 69,850 | 49,975 | 51.5 % | 89 % |
2. **Evaluation protocol** (`evaluation.py`, `scripts/evaluate_models.py`).
   - Accuracy and MCC on labelled samples, with a bootstrap CI that resamples dates.
   - Secondary diagnostics: AUC, results by year and by text availability, and all-days
     directional accuracy.
   - The paper's trading rule, run on *all* samples.
   - Neural models are run with 3 seeds and reported as mean ± sd.
3. **Model data** (`teanet/vocab.py`, `teanet/data.py`). Headlines are tokenised with the target
   ticker marked as `<tgt>`. Inputs: 335,642 messages, mean 12.9 tokens. Vocabulary: GloVe 6B-50d
   from the Hugging Face mirror `stanfordnlp/glove`, 32,988 words, covering **97.6 % of tokens**.
4. **Baselines** (`baselines.py`). Test results:
   - majority class: accuracy 51.53 %, MCC 0;
   - logistic regression on lagged prices: accuracy 51.03 %, MCC 0.003, CI [−0.017, 0.021].

   As the EDA suggested, there is no directional signal in prices.
5. **TEANet** (`teanet/model.py`, `teanet/train.py`). The paper's architecture and optimiser
   settings, with the StockNet auxiliary loss (α = 0.5) and early stopping on validation MCC:
   131k trainable parameters, about 6 min per epoch on CPU (3 runs in parallel on 16 vCPU).
   Results are in §7b.

### 7b. First results: TEANet, paper configuration (2026-12-01)

Test set, 2024-01 → 2026-11-13, 49,975 labelled samples. Full tables:
`reports/models/comparison_{test,validation}.md`.

| Model | Accuracy | MCC (95 % CI, date bootstrap) | AUC | Trading Sharpe (paper's rule) |
|---|---|---|---|---|
| Majority (= always long) | 51.53 % | 0 | 0.500 | 0.30 |
| Logistic regression on prices | 51.03 % | 0.003 [−0.017; 0.021] | 0.505 | 0.19 |
| **TEANet, 3 seeds** | **51.21 ± 0.28 %** | **0.006 ± 0.003**; seed 0 CI [−0.011; 0.016] | 0.503 | 0.32 – 0.63 |
| *Sanity check: same-day text (look-ahead, not a model)* | *52.55 %* | *0.041 [0.029; 0.054]* | *0.529* | *0.83* |
| Paper, StockNet dataset (tweets, 2014–15) | 65.16 % | 0.364 | – | – |

**Reading.**
- **TEANet does not beat the majority class.** Its MCC is not distinguishable from 0, and its
  trading result matches "always long". Seed 2 collapsed to predicting "up" for 99.9 % of samples;
  the other seeds predict "up" 70–87 % of the time.
- **It barely fits even the training set.** Training loss only goes from 0.943 to 0.934. On a 17k
  subsample: train accuracy 51.5 %, MCC 0.02. Validation MCC: −0.009 / −0.005 / +0.001.
- **Learning-rate schedule.** The paper's decay (×0.96 every 100 steps) was sized for about 625
  steps per epoch. We have 3,800, so the rate is divided by about 5 per epoch and is below 1e-5
  after 3 epochs. Learning effectively stops after 2 epochs.
- **The text pipeline works, but under-learns.** Given same-day news (deliberate look-ahead),
  TEANet reaches test MCC 0.041 [0.029; 0.054], significantly above 0. It reaches 0.079 on train
  but only 0.018 on validation. A 150-word lexicon rule on the same same-day headlines gets
  validation MCC 0.040 (0.137 on days with non-zero tone).
- **Interpretation so far.** Two effects add up:
  - next-day direction from newswires is genuinely hard (EDA: no lagged-tone signal);
  - the paper's training schedule, applied as written, under-trains on a dataset 6 times larger.

**Learning-rate diagnostic (done 2026-12-01).** `--decay-steps 600` gives the same decay *per
epoch* as the paper. Test set, 1 seed:

| Run | Accuracy | MCC [95 % CI] | AUC | Sharpe |
|---|---|---|---|---|
| TEANet, per-epoch schedule (`teanet_decay600`) | 50.00 % | −0.008 [−0.018; 0.002] | 0.493 | −0.59 |
| *Sanity check, paper schedule* | *52.55 %* | *0.041 [0.029; 0.054]* | *0.529* | *0.83* |
| *Sanity check, per-epoch schedule* | *51.47 %* | *0.059 [0.047; 0.072]* | *0.544* | *0.59* |

- **The schedule was a real handicap for learning.** With look-ahead text, the slower decay
  raises test MCC from 0.041 to 0.059 and AUC from 0.529 to 0.544.
- **It does not create a next-day signal.** With the slower decay, TEANet fits the training set
  much better (loss 0.942 → 0.891 against 0.934), but validation and test MCC stay at 0 or below.
  The model memorises 2016–2022 noise that does not carry over.
- **Conclusion for the replication.** TEANet's near-chance result is not an implementation
  artefact. Next-day direction is not predictable from MT Newswires headlines and lagged prices at
  the level the paper reports on StockNet tweets. The paper configuration stays our reference
  "same model". The decay-600 runs are kept as a documented diagnostic.
- **Calibration.** Models are skewed: they predict "up" 63–100 % of the time, while the sanity
  run with decay 600 predicts it only 20 % of the time. AUC is the cleaner ranking measure here,
  and the 0.5 threshold matters for accuracy.

### 7c. Public tweet benchmarks: BigData22 and ACL18 / StockNet (2026-12-01)

**Question.** Would data of the paper's type (tweets) give better results than MT Newswires? The
same model, same code and same evaluation protocol are run on:
- **BigData22** (Soun et al. 2022): 50 stocks, 2019-07 → 2020-06;
- **ACL18 = StockNet**: **the TEANet paper's own dataset 1**, with the paper's split dates.

Both come from the public `data.zip` of `github.com/deeptrade-public/slot`, through the module
`src/teanews/external/stocknet_format.py`. Details are in MODELE.md §8.

Test sets (3 seeds, mean ± sd). Reports: `reports/models/{bigdata22_calendar,bigdata22_strict,acl18_calendar}/`.

| Dataset (labelled test samples) | Model | Accuracy | MCC | Reference |
|---|---|---|---|---|
| BigData22, calendar rule (1,681) | TEANet | 50.23 ± 1.74 % | 0.001 ± 0.013 | SLOT paper: StockNet 52.99 / −0.016, SLOT 54.81 / 0.095 |
| | TEANet without text | 52.92 ± 1.36 % | 0.039 ± 0.029 | |
| | majority / logistic on prices | 52.94 % / 49.02 % | 0 / −0.031 | |
| BigData22, strict rule (1,681) | TEANet | 50.78 ± 1.59 % | 0.008 ± 0.018 | |
| **ACL18 / StockNet** (3,720) | TEANet | 50.68 ± 1.56 % | 0.016 ± 0.024 | **TEANet paper: 65.16 / 0.364**; SLOT paper's StockNet re-run: 53.60 / −0.025 |
| | TEANet without text | 50.13 ± 1.04 % | −0.007 ± 0.003 | TEANet paper: 59.99 / 0.170 |
| | majority / logistic on prices | 48.71 % / 51.29 % | 0 / 0 | |

**Reading.**
- **Tweets do not do better than newswires.** On both tweet datasets, TEANet stays at chance
  level, as it does on MT Newswires. On BigData22 it is even below its own price-only ablation.
  MCC confidence intervals are wide (about ±0.1) because the test sets are small (1.7k and 3.7k
  samples over 42 and 64 days).
- **The paper's dataset-1 result does not reproduce.** We obtain 50.7 % / 0.016, against 65.16 % /
  0.364 in the paper, with the paper's own data, split and hyperparameters. This agrees with
  independent re-runs: SLOT's authors obtain 53.6 % / −0.025 for StockNet on the same data. The
  best published tweet model on these benchmarks, SLOT, reaches 54.8–58.7 %.
- **The look-ahead convention is not the driver.** On BigData22, the calendar and strict rules give
  the same result (0.001 against 0.008).
- **Validation scores were misleading.** BigData22 validation is a single month (April 2020, 926
  samples): price-only runs reached a validation MCC of 0.2, which fell to 0.04 on test.
- **Consequence for the project.** The near-chance result is not specific to MT Newswires or to
  our data pipeline. The paper's headline numbers should be discussed critically in the report.
  The "different dataset" requirement is met by MT Newswires, and the public benchmarks serve as
  a control.

### 7d. Faithful reproduction on the paper's own dataset: original StockNet (2026-12-01)

**Instruction.** Assume the paper's results are true; reproduce its pipeline on its own dataset;
be careful about the test period; use the EDA to know beforehand whether the result is
reachable. Details are in MODELE.md §9; the EDA is in `reports/stocknet/eda.md`.

**What changed in the data preparation.**
- **Original release.** We now use the original StockNet data (`yumoxu/stocknet-dataset`):
  pre-tokenised tweets with UTC timestamps, plus raw and preprocessed prices.
- **Exact sample construction.** A line-by-line port of StockNet's `DataPipe.py`:
  - variable window of trading days in [td−4, td] (T = 2–5);
  - tweets dated td−5 … td−1;
  - sign labels for the auxiliary days;
  - the first 30 messages per position;
  - the message vector taken at the stock-symbol position;
  - GloVe Twitter 27B-50d;
  - input dropout 0.3 and 15 epochs.
- **Result: the sample set is exactly the paper's.** We get 20,339 / 2,555 / 3,720 labelled
  samples (StockNet's published counts), 26,614 in total, split 50.22 % / 49.78 % (TEANet's own
  numbers). So TEANet does **not** apply StockNet's "tweets on every day" filter, which would keep
  only 5,321 / 706 / 1,074 samples.

**What the EDA says before training.**
- **Timing.** 9.6 % of a file's tweets are posted after that day's New York close (a mild
  look-ahead in StockNet's convention). No tweet is filed under a date earlier than its posting.
- **Test regime.** Validation covers the August–September 2015 sell-off (44.6 % rises). The test
  starts with the **October 2015 rally** (67 % rises among eligible samples), so the validation
  and test regimes are opposite. A constant "up" scores 57.6 % on the eligible test subset (about
  StockNet's published 58.2 %) and 51.3 % on the full test.
- **Price features.** StockNet's preprocessed features (raw high/low over the adjusted close, and
  a close change in dollars) correlate only 0.08–0.28 with the paper's eq. (11).
- **Transparent models find no signal.** On the test set, AUC is between 0.45 and 0.51 for:
  - prices (51.7 % / 0.012);
  - TF-IDF on the previous day's tweets (46.6 % / −0.049);
  - TF-IDF + prices (49.0 % / 0.003);
  - *even same-day tweets, with look-ahead (52.6 % / 0.023).*
- **Expectation before training.** The data shows no trace of the signal needed for 65 % (MCC
  0.36). A deep model can exploit non-linear text patterns, but this gap is large.

**Configurations running** (3 seeds each, 15 epochs, best validation epoch):
- (a) TEANet protocol with eq. (11) prices;
- (b) the same with StockNet's preprocessed prices;
- (c) StockNet's code protocol, with the eligibility filter;
- plus a **diagnostic** run (`DIAG_*`) that logs the test score at every epoch, never used for
  selection. It shows whether *any* epoch, i.e. selection on test, would approach 65 %.

**Results** (`reports/models/stocknet_paper/`, `stocknet_stocknet/`):

| Configuration (test, 3,720 samples, 3 seeds) | Accuracy | MCC | AUC | Eligible subset (1,074) |
|---|---|---|---|---|
| Majority | 51.29 % | 0 | 0.500 | 57.64 % |
| Logistic regression on prices | 49.46 % | −0.015 | – | 49.26 % |
| **(a) TEANet protocol, eq. (11) prices** | **51.95 ± 2.01 %** (53.4 / 49.1 / 53.4) | **0.035 ± 0.049** (0.069 / −0.035 / 0.070) | 0.525 / 0.498 / 0.528 | 55.09 % |
| (b) same, StockNet preprocessed prices | 50.56 ± 0.92 % | 0.003 ± 0.025 | – | 52.36 % |
| (c) StockNet code protocol (eligible training) | 50.15 ± 0.85 % | 0.009 ± 0.036 | – | 48.85 % |
| *Diagnostic: best of 15 epochs chosen ON TEST (seed 0)* | *53.39 %* | *0.069* | | |
| *TEANet paper* | *65.16 %* | *0.364* | | |
| *StockNet paper / SLOT's re-run of StockNet* | *58.23 % / 53.60 %* | *0.081 / −0.025* | | |

**Reading.**
- **Our best faithful configuration is (a):** 53.4 % / MCC 0.07 for 2 seeds out of 3. That is
  StockNet's published MCC level (0.081), but on a test set whose majority rate is 51.3 %. The
  third seed is at chance, so the average is 52.0 % / 0.035, and seed 0's confidence interval
  [0.001; 0.134] barely excludes 0.
- **Even selecting the epoch on test does not approach 65 %.** The best of 15 epochs is 53.4 %,
  and every other epoch is between 49.8 % and 51.3 %.
- **StockNet's preprocessed price features hurt.** They fit the training set faster (loss 0.93
  against 1.04) and overfit, probably because their raw/adjusted mix encodes the stock's identity.
- **The "tweets on every day" filter does not help** (c).
- **The EDA predicted this.** No transparent model finds any signal, not even with same-day tweets.
- **Conclusion.** With the paper's own data, its exact sample set (26,614 targets) and a faithful
  pipeline, TEANet's 65.16 % / 0.364 is not reproduced. The result is in line with StockNet's
  published 58.2 % / 0.081, which equals the up rate of its eligible test subset (57.6 %), and with
  independent re-runs (SLOT: 53.6 %). If the paper's numbers are right, the gap must come from
  something the paper does not describe: test-set selection, a different split or evaluation
  protocol, label alignment, or an implementation detail of the model. To discuss in the report.


**Next.**
1. Paper's ablations, flags already in place: `--no-text` (W/O text) and `--no-price` (W/O price).
2. **Key modelling choice to modify (requirement b).** Candidates, ordered by our preference:
   - **Lag window length:** 5 → 10 or 20 sessions. The paper's central claim is that a short
     window solves temporal dependence, and this tests it directly. The paper's own lag 7 / 10
     ablation uses calendar days.
   - **Label thresholds:** volatility-scaled thresholds instead of the fixed ±0.5 %. The dropped
     share swings from 22 % to 44 % with the regime.
   - **Cost function:** class-weighted or focal loss, or a target that keeps the dead-band days.
   - **Text encoder:** frozen FinBERT sentence embeddings in place of GloVe and the Transformer
     encoder.
3. Write the report and slides. Discuss the paper's claims against our evidence.

## 8. Open questions and risks

- **Ticker mapping.** News tickers are historical and price tickers are current. The universe
  filter avoids the problem (META is excluded), but a point-in-time ticker history would be more
  accurate. Possible
  sources: `security_master`, or Compustat identifier spans in `maqi-spglobal-clean`.
- **Dividends are missing** from the returns. Consider the functional daily equity panel
  (`return_total_daily`) if it is accessible.
- **Archive coverage and time stamps.** The archive's ReleaseTime is New York local time. The
  converter's convention is reused for the November repeated hour (the later instant is used).
- **Licence grey zone.** Persistent Parquet caches on the platform disk. `maqi_data` itself caches
  on the platform, so this looks accepted, but the strict reading of the policy prefers
  session-only scratch. Purge with `python scripts/build_data.py --purge` when the project ends.
- **Model weights and embeddings** may be exported (course rule), but no raw text snippet may be,
  for example in the report's error analysis: show aggregates or paraphrases.

## 9. How to work on this project (people and AI agents)

- **One git repo, synchronised through the MaQI forge** (`origin`, `main`). Edit on the Mac and
  push. On the platform, `~/maqi-teanet` is a clone: `git pull`, run, then commit and push the
  outputs that may leave (`reports/`, figures). The README has the diagram.
- **Export rule** (teachers, as reported by Mathias on 2026-11-30): everything except raw data
  may leave the platform, including code, trained models and figures. Models stay on the platform
  by default (`models/` is gitignored); copy selected ones to the Mac for storage only.
- **Platform auto-snapshots.** The platform commits every `~/maqi-*` folder to its local git repo
  about every 10 min ("snapshot YYYY-MM-DD HH:MM UTC" commits on `main`). `~/maqi-teanet` is
  configured with `pull.rebase=true` and `rebase.autoStash=true`, so `git pull` replays those
  snapshot commits on top of the forge. If a snapshot commit is pushed, it is harmless noise.
  Do not rename the folder: `~/maqi-*/src` is what puts `teanews` on `PYTHONPATH`.
- An AI agent working from the laptop can drive the platform through Claude in Chrome: open the
  JupyterLab tab, start a kernel, and run code. Rules for agents:
  - **print aggregates only** (shapes, counts, means), never rows of headlines or prices;
  - never download data to the laptop;
  - the only things to bring back are `reports/*.html` and `reports/*.json`.
- Long jobs: start them as a background subprocess on the platform, log to
  `~/maqi-teanet/*.log`, and poll the log.
- After every session, update §5 (findings), §6 (decisions) and §7 (next steps).
