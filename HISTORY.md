# Research log

Each entry matches one commit.

## 1. Starting point and pre-registration

The earnings surprise assignment for Machine Learning for Business (Spring 2026) asked for a model that scores S&P 500 companies before their earnings reports, a strategy and a deck. I found no written brief in my files; the deck's slide headings show what was asked. My submitted notebook pulled 150 companies' earnings history and ratios from yfinance (127 had data) and reported a test AUC of 0.6336 with a 62.6% hit rate above a 0.70 threshold.

Reading it again: the ten company ratios come from `yfinance.Ticker.info`, which returns current values, so every past quarter got the download-day ratios; the grid was ranked by test AUC; and the code comment's "about 80 / 20" split is really about 42 / 58. The submitted notebook, script, outputs and deck stay local.

Before downloading prices or fitting anything I committed `config.yaml`: the earnings file and its SHA-256, the point-in-time features, the 2023 cut-off, expanding-window model choice on the four 2022 quarters, the submitted XGBoost grid, the quarterly top-20 strategy and six claims. Two claims (c1 constant ratios, c4 the submitted grid re-run) are marked not blind because I had already seen the evidence.

## 2. Features, models, strategy and the write-up

The timestamps turned out to be UTC (clusters at 10 to 13 and 20 to 21 hours, which are before the New York open and after its close), so each report is placed before the open, during the session or after the close before the price features are cut. One ticker (PSKY) has no yfinance price history under its current symbol.

The submitted code, re-run on the saved data, reproduces 0.6336 when ranked by test AUC and gives 0.6020 when ranked by its own cross-validation. Point-in-time XGBoost reaches 0.6646 on test; the submitted feature set under the same protocol 0.6225, so the ratio snapshot made the model worse. Last quarter's surprise alone gives 0.6206; logistic regression 0.6037.

The quarterly top 20 beat at 70.7% against a 47.4% base rate, better in all 14 test quarters, but their average stock move over the report window equals the rest's. c6 fails. After the first run I added the quarter-by-quarter comparison with t-statistics, and the beat rate by year, which shows 2020 and 2021 at about 69% and later years near 46% to 51%.
