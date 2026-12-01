# TEANet on financial newswires: stock movement prediction with MT Newswires and US equities

Course project for **Machine Learning for Financial Time Series** (MScT MaQI, ENSAE 3A, 2026/2027,
J.-D. Fermanian and A. Khaleghi). The project has a group of three.

**Paper:** Q. Zhang, C. Qin, Y. Zhang, F. Bao, C. Zhang, P. Liu (2022), *Transformer-based attention
network for stock movement prediction*, Expert Systems with Applications 202, 117239 (TEANet).
The PDF is in `docs/`.

**What the course asks for** (from `docs/MLFinancialTimeSeries_MaQI_validation_2026.pdf`):
1. Read, understand and discuss the paper.
2. Illustrate its results by implementing the algorithm,
   - **on a different dataset.** We use MT Newswires financial wire stories, not tweets, with
     2016–2026 US equities, not 2014–2015 StockNet.
   - **with one key modelling choice changed.** Candidates are listed in `RESEARCH_PROCESS.md` §7.
3. Deliver a report of at most 10 pages plus slides (or notebooks) by **15 Dec 2026**. The oral
   defence is due by **19 Dec 2026**.

> **Where things stand:** see `RESEARCH_PROCESS.md`, which holds the research log, decisions,
> findings and next steps. Read it before you continue the project, whether you are a person or
> an AI agent.

---

## ⚠️ Data licence: read this first

The data is licensed to École Polytechnique: MT Newswires, and S&P Global for Compustat.
The MaQI usage policy (<https://maqi.ai.msct.fr/handbook/getting-started/data/auth/>) says:

- **Licensed data enters a working environment and does not leave it.** The working environments
  are the **MaQI platform** (your JupyterLab, for example `https://stu-stargazer.maqi.ai.msct.fr`)
  or a Colab session. **Your laptop is not one.**
- Platform credentials are issued automatically, last 12 h and **only work from that server**.
  Never copy a key.
- What may leave is **analysis**: numbers, figures, model weights, text. **Never records**: no
  headlines, no price rows, no Parquet extracts, however small.

**Course rule (from the teachers, as reported on 2026-11-30):** everything that is not raw data
may be exported, including code, trained models and figures. **Raw data never leaves the
platform.**

Consequences for this repo:
- All code that reads data runs **on the platform**.
- The cache lives in the private platform folder `~/.cache/teanet`. It is not the shared
  `maqi_data` cache, and it is never committed. `.gitignore` blocks `*.parquet`, `*.zip`,
  `*.xml` and `data/`.
- `reports/` contains **aggregates only**: the EDA HTML and its JSON of statistics.
- Clear notebook outputs that show records before you commit.

## Data used

| Source | Access | Coverage | Content |
|---|---|---|---|
| MT Newswires raw North-America archive | `maqi-newswires/archive/noam-archive.zip` (s3fs via `maqi_data.filesystem()`) | 2016-01-01 → 2026-07-10 | XML stories: ReleaseTime (New York time), headline, body, tickers, topic codes. No ISIN. |
| MT Newswires clean delivery `20261120130713` | `maqi_data.read("newswires/stories")` and `"newswires/story_tickers"` | 2026-07-07 → 2026-11-20 | Same fields, in Parquet, with release_time in UTC |
| Daily prices (OHLCV), S&P Global Compustat | `maqi_data.spglobal.scan("ohlcv-daily")` (Polars) | 1983 → 2026-11-13 | close/high/low/volume, `adj_factor` (splits), current ticker |
| Security master, S&P Global | `maqi_data.read("security-master")` | snapshot | issue type `TPCI`, used to keep common shares (0) and ADRs (F) and to drop ETFs (%) |

**Volumes (built 2026-11-30):**
- 2.45 M MT Newswires stories (2016-01-01 → 2026-11-20).
- A universe of **100 US common shares and ADRs**: the most covered by *focused* news (stories
  tagging three or fewer tickers), each with ≥ 95 % price coverage.
- 2,733 sessions and 273k stock-days, of which **190,840 are labelled** with the paper's thresholds.
- 339k universe messages.

Known data issue: the clean MT Newswires delivery has **no story between 2026-10-02 and
2026-10-26**. Affected rows are flagged `news_missing` and `gap_in_lag` in the panel.

Figures are in `reports/eda_report.html`.

## Repository layout

```
README.md                  this file
RESEARCH_PROCESS.md        research log: context, decisions, findings, next steps (keep it updated)
MODELE.md                  TEANet implementation choices: paper / unspecified / adapted (in French)
docs/                      paper, course instructions, MaQI news-access examples (mtn_research, notebooks)
src/teanews/               Python package (importable on the platform from ~/maqi-teanet/src)
  config.py                constants: sources, sample, the paper's thresholds and lag, cache location
  news.py                  MT Newswires: archive XML parser, clean-delivery reader, dedup, ticker links
  prices.py                Compustat OHLCV: adjusted prices, returns, the paper's price features and labels
  align.py                 NYSE session calendar, point-in-time "slot" of each story, lag windows
  text.py                  headline categories (regex) and a small finance lexicon tone, for the EDA only
  dataset.py               end-to-end build: stories → links → universe → messages → panel (cached)
  eda/stats.py             aggregate-only EDA computations
  eda/report.py            self-contained interactive HTML report (Plotly)
  eda/notes.py             narrative text of the report
  eda/models_report.py     HTML report on the models, built from the aggregates in reports/models/
  splits.py                sample index (stock, target day) and chronological train/validation/test split
  evaluation.py            common evaluation: accuracy, MCC (+ bootstrap CI), breakdowns, trading simulation
  baselines.py             reference models: majority class, logistic regression on lagged prices
  experiment.py            cached loaders shared by the modelling scripts
  teanet/vocab.py          tokenisation, target-ticker marking, GloVe-50 (Hugging Face mirror)
  teanet/data.py           model-ready arrays (prices, labels, messages per stock-day) and batches
  teanet/model.py          TEANet in PyTorch and its auxiliary loss
  teanet/train.py          training (paper's optimiser settings, early stopping on validation MCC)
  external/stocknet_format.py  public tweet benchmarks (BigData22, ACL18 = StockNet, CIKM18) converted
                           to the same tables; selected with --dataset in every modelling script
scripts/
  build_data.py            build or refresh every cached table (on the platform)
  run_eda.py               compute the aggregates and render reports/eda_report.html and eda_stats.json
  run_models_report.py     render reports/models_report.html (no data access needed)
  make_splits.py           sample index, split and model data (tokens, vocabulary)
  run_baselines.py         predictions of the reference models
  train_teanet.py          train TEANet (--seeds, --no-text, --no-price) and store its predictions
  evaluate_models.py       compare every stored model on the validation or test split
reports/
  eda_report.html          exploratory data analysis (aggregates only)
  models_report.html       model results on every dataset: overview, training, diagnostics, StockNet reproduction
  eda_stats.json           the aggregates behind the report
  models/                  split summary, training curves, comparison tables (aggregates only)
models/                    trained weights (platform only, gitignored)
```

## Workflow: one repo, synchronised between the Mac and the MaQI platform

```
  Mac (edit code)  ──git push──▶  MaQI forge (origin)  ──git pull──▶  platform ~/maqi-teanet (run)
        ▲                                                                        │
        └──────────── git pull ◀── reports/ (aggregates) pushed from the platform ┘
```

- **Remote:** `origin = https://git.maqi.ai.msct.fr/mathias.pisch/Project_ML_for_Financial_Times_Series`,
  a private repo on the MaQI forge. Branch `main`.
- **On the Mac:** edit, commit and `git push`. The Mac never holds data.
- **On the platform** (`https://stu-stargazer.maqi.ai.msct.fr`): `~/maqi-teanet` is a **git
  clone** of the same repo. The platform already has a credential helper for the forge. The
  platform adds `~/maqi-*/src` to `PYTHONPATH`, so `import teanews` works in any notebook.
  ```bash
  cd ~/maqi-teanet && git pull            # get the latest code
  python scripts/build_data.py            # data → ~/.cache/teanet (outside the repo, never committed)
  python scripts/run_eda.py               # → reports/eda_report.html, reports/eda_stats.json
  git add reports && git commit -m "Update EDA report" && git push    # outputs back to the Mac
  ```
- **What stays on the platform:** raw data and its derived tables (the cache in
  `~/.cache/teanet`) and trained models (`models/`, gitignored). Copy a model to the Mac only on
  purpose, for storage. Exporting models is allowed by the course rule, but they are large.

## Running it (on the platform)

1. **Build the data.** This takes about 6 min to parse the archive and about 2 min for prices and
   tables, and it resumes where it stopped:
   ```bash
   cd ~/maqi-teanet && python scripts/build_data.py
   ```
   The results are cached in `~/.cache/teanet/`: `news/*.parquet`, `prices/*.parquet`, and
   `research/{universe,calendar,messages,panel}.parquet`. To rebuild only the universe and panel
   after a rule change, delete `~/.cache/teanet/research/` and rerun. `--refresh` re-parses
   everything.
2. **Run the EDA:**
   ```bash
   python scripts/run_eda.py            # add --recompute after changing the data
   ```
3. **Use the tables in a notebook:**
   ```python
   from teanews import dataset
   d = dataset.build_all()          # reads the cache: d.universe, d.calendar, d.messages, d.panel
   ```
4. **Models** (choices in `MODELE.md`):
   ```bash
   python scripts/make_splits.py                  # samples, split, tokens + GloVe vocabulary (~1 min)
   python scripts/run_baselines.py                # majority, logistic on prices
   python scripts/train_teanet.py --seeds 0 --threads 5   # ~4-5 min per epoch on CPU; run seeds in parallel
   python scripts/evaluate_models.py              # -> reports/models/comparison_test.md
   ```
   The same commands run on the public tweet benchmarks with `--dataset bigdata22` or
   `--dataset acl18`, plus `--tweet-rule strict` for the no-look-ahead variant. Results go to
   `reports/models/<dataset>_<rule>/`.
5. **Purge the cache** at the end of the project: `python scripts/build_data.py --purge`.

The platform environment (`env_stu_stargazer`, Python 3.12) already has pandas, pyarrow, s3fs,
polars, maqi_data, torch 2.14 (CPU), transformers, scikit-learn, statsmodels and plotly. Nothing
needs installing. Hugging Face and PyPI are reachable from the platform.

## Key conventions

- **Story slot:** the first NYSE session whose close is strictly after the release time.
  16:00 New York is the close, 13:00 on early-close days. To predict the movement of day `td`
  (close `td−1` → close `td`), only stories with slot ≤ `td−1` are used. The paper's 5-day lag
  window is therefore slots `td−5 … td−1`, with no look-ahead.
- **Label, as in the paper:** 1 if the return is > +0.55 %, 0 if it is ≤ −0.50 %; stock-days in
  between are dropped.
- **Return:** split-adjusted close-to-close (`close / adj_factor`). Dividends are not included.
- **Price features, as in the paper (eq. 10–11):** `[close, high, low]_t / close_{t−1} − 1`.
- **Stories:** one row per story. We keep the first revision and drop retracted stories.
  Tickers without an exchange suffix are US listings (`BRK.B`-style class suffixes are kept too).
- **Tickers** in the price data are *current* tickers (META for the whole history). News uses the
  ticker valid at the time (FB before June 2022). The universe requires focused news in ≥ 10 of
  the 11 years, which excludes renamed companies such as META.
- **Universe:** common shares and ADRs only. ETFs such as USO, SPY or IEF are the most-tagged
  "tickers" in the feed and must be excluded. There is one share class per company (GOOG kept,
  GOOGL dropped).


## Perso (à conserver, ne pas toucher)

### Point de situation à la fin du setup de préparation des données :

The data pipeline and the EDA report are both done. The repo is now one git repo kept in sync between your Mac and the MaQI platform, and everything is pushed: the Mac, the forge and ~/maqi-teanet on the platform are all at commit cf16a76.

Where it runs. The MaQI policy says licensed data must not leave the platform, and the platform's data keys only work from your server. So all data code runs in your JupyterLab (stu-stargazer), and I drove it from Chrome. The Mac holds code and aggregate results only. Derived tables are cached privately in ~/.cache/teanet on the platform, never in git.

Data access (the src/teanews package):
- News: 2.45M MT Newswires stories from 2016-01 to 2026-11-20. The clean MaQI delivery only starts in July 2026, so I also parse the raw North-America archive, which goes back to 2016. A full rebuild takes about 8 minutes.
- Prices: Compustat daily prices. The documented reader took over 10 minutes for 400 tickers, so I switched to a faster one (55 s).
- Universe: the 100 US stocks or ADRs (foreign shares listed in the US) with the most stock-specific news.
- Panel: 273k stock-days, of which 190,840 get the paper's up/down label.
- No look-ahead: each story only counts towards predictions made after the first market close that follows it.

Data problems found and handled:
- My first universe was about 35% ETFs (SPY, USO, XLF…), because the feed tags them on market summaries. It is now limited to ordinary shares and ADRs, like the paper's stock set.
- The clean news delivery has no stories from 2 to 26 October 2026. Those days are flagged, so they aren't read as "no news".
- META is excluded: its news is under FB until 2022 while the price data uses META throughout.
- Returns are split-adjusted but don't include dividends. This is noted as a limitation.

EDA report: reports/eda_report.html, interactive and aggregates only. Main findings:
- With the paper's ±0.5% thresholds, 30% of stock-days are dropped (paper: 39%) and labels are balanced (51.6% up). The share dropped swings between 22% and 44% depending on how volatile the year is.
- 64% of stories come out outside trading hours. Grouping news by calendar day, as the paper does, would mix in news released after the close.
- 87% of samples have at least one story in the 5-day window. Headlines are short (median 12 words), so the paper's 40-word cap never applies.
- News predicts the size of next-day moves (1.2% → 1.9% average absolute move as story count grows), not their direction. A simple positive/negative word count has no next-day signal, so expect a hard prediction task.
- Analyst upgrades and downgrades move the stock about ±2%, but half of that move happens the day before the story.

Docs: README.md covers the licence rules, the Mac ⇄ platform workflow and how to run everything. RESEARCH_PROCESS.md is the hand-over file: paper summary, data facts, findings, decisions with reasons, next steps and risks.

How the sync works:
- Your edits: commit and push on the Mac, then run git pull in ~/maqi-teanet.
- Outputs: commit and push from the platform, then pull on the Mac.
- Platform snapshots: I found the platform automatically commits every ~/maqi-* folder about every 10 minutes. The folder is configured so git pull copes with those commits, and they're harmless.
- Models: they stay on the platform by default (models/ isn't tracked by git).
- Commits: I pushed three commits straight to main, since it's the only branch and the sync target.

Your decision next: which modelling choice to change for the course requirement. My first choice is the lag window, 5 → 10 or 20 days, because it directly tests the paper's main claim. Another good option is thresholds scaled to volatility, given how much the dropped share moves between years.


## Infos pour utiliser le répo (ne pas modifier ceci):

**Configuration initiale**

Pas de mot de passe à connaître : l'accès au compte passe par le portail. Pour cloner depuis VS Code, il suffit de créer un jeton :

1. Se connecter au portail, puis ouvrir [https://git.maqi.ai.msct.fr/user/settings/applications](https://git.maqi.ai.msct.fr/user/settings/applications)
2. Cliquer sur « Generate new token » : saisir un nom (ex. vscode-laptop), sélectionner la permission *repository : Read and write*, puis générer.
3. Copier le jeton immédiatement (il ne s’affiche qu’une seule fois).
4. Dans VS Code : renseigner l'identifiant `mathias.pisch` et utiliser le jeton comme mot de passe.

Il est possible de le supprimer sur la même page une fois qu'il n'est plus nécessaire. L'arrêt du serveur est normal : il s'éteint après 30 minutes sans connexion, et l'option « Start it from the portal » permet de le relancer.

---

**Utilisation au quotidien**

Une fois configuré, le dépôt fonctionne comme un dépôt Git classique (les données restant sur la plateforme MAQI, le code peut être édité en local mais doit être exécuté sur la plateforme) :

* **Du local vers la plateforme :** effectuer un `git push` en local, puis exécuter `git pull` sur la plateforme MAQI pour récupérer les modifications.
* **De la plateforme vers le local :** la plateforme MAQI effectue un `git push` automatiquement toutes les 10 minutes (un push manuel reste également possible sans conflit). Pour récupérer ces modifications en local, il suffit d'exécuter `git pull`.