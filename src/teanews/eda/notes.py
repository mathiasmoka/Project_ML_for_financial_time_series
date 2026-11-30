"""Narrative text of the EDA report, keyed by figure. Written from the aggregates of the
2026-11-30 run (reports/eda_stats.json); revisit it whenever the data or the universe changes.
HTML is allowed (the strings are inserted as-is)."""

NOTES: dict[str, str] = {
    # 1 · Data
    "data": "Two MT Newswires sources are stitched into one story table. The raw North-America "
            "archive (XML, 2016-01-01 → 2026-07-10) and the clean MaQI delivery (Parquet, 2026-07-07 → "
            "2026-11-20) use the same vendor identifiers, so their 4-day overlap is removed exactly. Each "
            "story is kept once, at its first revision; retracted stories are dropped. Prices come from the "
            "S&amp;P Global Compustat mirror.",
    "monthly": "The volume is stable at about 210–265k stories a year, with a median of 18.8k a month. "
               "It peaks in April 2020 (30.1k, COVID). <b>The clean delivery has a 24.7-day hole</b> "
               "(no story between 2026-10-02 06:35 and 2026-10-26 23:55 UTC). Those stock-days are flagged "
               "<code>news_missing</code> and excluded from every news statistic; they must not be read as "
               "'no news'.",

    # 2 · Corpus
    "news": "MT Newswires is a professional wire: short factual headlines about listed companies, "
            "market wraps, analyst actions and earnings. That is a very different register from the "
            "tweets of the paper's StockNet dataset, which carry investor opinion.",
    "hour": "Releases peak at 16:00 New York time (11 % of stories), when results and after-hours "
            "movers come out. 21 % fall between 07:00 and 09:00, before the open. Saturdays and Sundays "
            "carry 0.3 % of stories.",
    "phase": "40 % of stories come out before the open and 24 % after the close; only 36 % appear "
             "during regular trading. Grouping text by calendar day, as the paper does, would therefore "
             "mix news released after the close with the close-to-close move it is meant to predict. "
             "Our slot rule (first close strictly after release) removes this look-ahead.",
    "story_type": "About 60–65 % of stories are flagged Extended-Hours, rising to 76 % in 2026. The "
                  "field describes the session context of the story, not its content.",
    "tickers": "79 % of stories tag exactly one ticker. The long tail (2 % tag more than 10) consists "
               "of market wraps and lists. 69 % of ticker links are US listings.",
    "lorenz": "Coverage is very concentrated: the top 1 % of US tickers account for 29 % of mentions "
              "and the top 10 % for 71 %. A stock-movement universe must therefore be chosen by coverage, "
              "as the paper's most-discussed 88 stocks were.",
    "top": "Counted over all stories, the most-tagged 'tickers' are <b>ETFs</b> (USO, UNG, Treasury "
           "ETFs such as IEF and SHY), attached to commodity and rates wraps. A first version of the "
           "universe was contaminated by them, so the universe now keeps only common shares and ADRs "
           "(Compustat TPCI 0/F).",
    "top_focused": "Restricted to <i>focused</i> stories (three tickers or fewer, 67 % of US links), the "
                   "ranking is the expected one: AMZN, AAPL, TSLA, GOOG, MSFT, BA, NVDA, WMT… "
                   "(USO remains as an ETF and is removed by the security-type filter).",
    "headline": "Headlines are short: median 12 words, 99th percentile 25. <b>The paper's 40-word cap "
                "per message never binds</b> on headlines. The body lead could be appended (median body "
                "81 words) if more text is wanted.",
    "body": "Bodies are short as well (median 81 words, 95th percentile about 300). About 12 % of "
            "stories have an empty or one-word body: headline-only items such as flashes and movers.",
    "topics": "Vendor codes are mostly geographic or market tags (NOAM, STOK, USUS) and session tags "
              "(EXTND, PMKT, AFTRH). Content-bearing codes include GAIN/LOSE (movers), ANACT (apparently analyst "
              "actions, 21 %) and EARN (19 %).",
    "categories": "By headline regex, earnings or guidance items make up about 23 % of headlines, and "
                  "analyst upgrades or downgrades about 6 %. Analyst actions became more frequent over "
                  "the sample (up 1.9 % → 3.9 %, down 2.6 % → 4.1 % between 2016 and 2025), while M&amp;A "
                  "headlines fell (4.6 % → 2.5 %).",

    # 3 · Universe and prices
    "prices": "The universe is the 100 most-covered US common shares or ADRs, ranked by number of days "
              "with focused news. It contains 93 US companies and 7 ADRs (BP, AZN, BABA, NVS, GSK, SNY, "
              "TM, …). The paper's StockNet set also contains ADRs and no ETFs.",
    "funnel": "343 of the 400 equity candidates pass the filters on price coverage and news in every year. "
              "The universe keeps the top 100, one share class per company (GOOG kept, GOOGL dropped).",
    "excluded": "META is excluded on purpose: MT Newswires tagged it FB until mid-2022, while Compustat "
                "uses the current ticker for the whole history. Its news therefore stops at the ticker "
                "change. UBER, TWTR, MRNA, SNAP and COIN lack full price history (IPO or delisting inside "
                "the sample).",
    "ret_hist": "Daily returns have a standard deviation of 2.2 % and are strongly fat-tailed (excess "
                "kurtosis 21.7, against a normal with the same standard deviation in orange). "
                "The ±0.5 % band removed by the paper's thresholds sits in the densest part of the "
                "distribution.",
    "labels": "With the paper's thresholds, 30.1 % of stock-days are dropped (the paper: 38.7 % on "
              "2014–2015 tweets data). Among labelled days, 51.6 % are rises (the paper: 50.2 %). "
              "<b>The dropped share depends on the volatility regime</b>: 43.6 % in calm 2017 against "
              "21.6 % in 2020 and 2022. Fixed thresholds therefore select different kinds of days in "
              "different years, which motivates the volatility-scaled thresholds listed as a candidate "
              "modification.",
    "vol": "Turbulence varies by a factor of 8 over the sample: from 0.8 % (April 2017) to 6.4 % (6 "
           "April 2020) mean absolute daily return, with episodes in 2018, 2020, 2022 and 2025. A "
           "model trained on 2016–2022 meets a different regime in the test years.",
    "acf": "Returns are almost serially uncorrelated (|ρ| &lt; 0.05 at every lag; P(rise | rise "
           "yesterday) = 50.4 % against 52.3 % after a fall, a slight reversal). Absolute returns are "
           "persistent (ρ ≈ 0.25 at lag 1, still 0.19 at lag 10). Lagged prices predict the <i>size</i> "
           "of moves much better than their <i>sign</i>.",

    # 4 · Links
    "links": "Do the stories line up with price moves, and is any of that usable at the previous close? "
             "In this section, 'abnormal' means the stock return minus the equal-weighted universe return "
             "of the day. Stock-days in the feed hole are excluded.",
    "n_news": "46 % of stock-days have at least one story in their slot; when they do, the median is 2 "
              "and the 99th percentile 16. <b>The paper's cap of 30 messages per day binds on 0.1 % of "
              "stock-days only.</b>",
    "lag_text": "86 % of labelled samples have at least one story about the stock in the 5-slot lag "
                "window (median 3 stories). This is stable across years, so dropping text-less samples, "
                "as StockNet does, would cost about 14 % of the data.",
    "abs_same": "Same-day reaction: mean |abnormal return| grows from 1.1 % on days without news to "
                "2.6 % with 8–15 stories and 5.5 % with 16 or more. News days are high-volatility days.",
    "abs_prev": "The effect survives one day (1.2 % → 1.9 %): news known at the previous close predicts "
                "a larger move, consistent with volatility clustering. This information concerns the "
                "magnitude of the move, not its direction.",
    "leadlag": "The correlation peaks on the same day (0.10). It is larger at k = −1 (0.06) than at "
               "k = +1 (0.05), so price moves also <i>generate</i> news: the wire reports movers and "
               "reactions. A part of the text is therefore a lagged description of prices.",
    "car": "Analyst actions move prices in the expected direction (about ±2 % cumulative), but about "
           "half of the move happens <b>before</b> the story's slot (≈ ±1 % by day −1). Many target "
           "changes follow earnings jumps, so they partly react to the move. There is no drift after day "
           "0. Earnings and M&amp;A headlines average about zero because the category does not carry "
           "the sign of the news.",
    "tone": "A simple lexicon tone of the headlines known at the previous close has <b>no "
            "next-session directional power</b> (abnormal returns ≈ 0; P(rise) 51.0 / 51.4 / 50.9 % for "
            "negative / neutral / positive). The same tone measured on <i>same-slot</i> stories lines up "
            "strongly with the same-day move (−0.40 % against +0.35 %). Any predictive value must "
            "therefore come from richer text modelling, which is the paper's claim, or from the "
            "magnitude channel.",
    "splits": "Labels are balanced in every split (51.5–52.1 % rises). The test period (2024 → Nov 2026) "
              "has about 51.6k samples. The validation year 2023 is calm, so consider a second validation "
              "window if results are unstable.",

    # 5 · Implications
    "implications": """<ul class="tight">
<li><b>Dataset (requirement a) is ready</b>: 190k labelled stock-days (100 stocks × 2,733 sessions, 2016 → 2026), 86 % with text in the lag window. That is about 7 times the size of the paper's dataset 1 (26.6k targets).</li>
<li><b>Text input</b>: use headlines (≤ 25 words, so the 40-word cap is irrelevant), optionally with the body lead. Mark the target ticker and filter or down-weight market wraps (23.5 % of universe messages tag 6 or more tickers).</li>
<li><b>Point-in-time slots</b> instead of calendar days: 64 % of stories come out outside regular hours. Keep the strict rule; it is also a fair point to discuss about the paper's protocol.</li>
<li><b>Expect a hard task</b>: no directional signal in lagged returns or in lexicon tone. The text is partly a description of past moves. An accuracy near the paper's 56 % "satisfactory" level would be a strong result here; report MCC and compare against price-only and text-ablated baselines.</li>
<li><b>Candidates for the modified modelling choice (requirement b)</b>: (1) lag window 5 → 10/20 sessions (the paper's central "small sample" claim); (2) volatility-scaled thresholds instead of fixed ±0.5 % (the dropped share swings from 22 % to 44 % with the regime); (3) a class-weighted, focal or magnitude-aware loss; (4) a FinBERT text encoder in place of GloVe and the Transformer encoder.</li>
<li><b>Data hygiene</b>: exclude samples whose lag window hits the October 2026 feed hole (<code>gap_in_lag</code>). Returns exclude dividends, and META is absent because of its ticker change; both are documented limitations.</li>
</ul>""",

    # 6 · Method
    "method": """<ul class="tight">
<li><b>Slot</b>: the first NYSE session whose close is strictly after the release time (16:00 New York, or 13:00 on the day after Thanksgiving, 24 Dec and 3 Jul). The features for target day <i>td</i> use slots <i>td−5 … td−1</i>; the slot <i>td</i> is used only for contemporaneous statistics.</li>
<li><b>Sessions</b>: dates on which at least 80 % of the 400 candidate stocks have a price (2,733 sessions, 2016-01-04 → 2026-11-13).</li>
<li><b>Returns</b>: close / adj_factor (splits), without dividends; no return across gaps of more than 5 days; |r| &gt; 100 % discarded. <b>Labels</b>: 1 if r &gt; +0.55 %, 0 if r ≤ −0.50 %, otherwise dropped. <b>Abnormal return</b>: r minus the equal-weighted universe mean of the day.</li>
<li><b>Tickers</b>: MT Newswires US tickers carry no venue suffix. Compustat tickers are current tickers, so a company that changed symbol shows a news gap; such companies are filtered out by the requirement of focused news in ≥ 10 of 11 years.</li>
<li><b>Headline categories and tone</b>: transparent regex and a ~150-word finance lexicon (<code>src/teanews/text.py</code>), used for description only.</li>
<li><b>Licence</b>: computed on the MaQI platform. This page contains aggregates only (counts, shares, means, quantiles) and no vendor record.</li>
</ul>""",
}
