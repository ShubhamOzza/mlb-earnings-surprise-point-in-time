# Can a model tell which companies will beat earnings estimates, using only what was known beforehand?

The earnings surprise assignment for Machine Learning for Business (UT Dallas MS FinTech, Spring 2026) asked for a model that scores S&P 500 companies before their earnings reports, a strategy built on the score, and a deck to sell it. My submitted version reported a test AUC of {{targets.submitted.test_auc:.4f}}, but ten of its fourteen features were today's company ratios copied onto every past quarter, and its model was picked by test AUC. This rebuild (done after submission) uses only features that existed before each report.

Full write-up: [`notebooks/Earnings_Surprise_Point_in_Time.ipynb`](notebooks/Earnings_Surprise_Point_in_Time.ipynb) (project page: [shubhamozza.github.io/mlb-earnings-surprise-point-in-time](https://shubhamozza.github.io/mlb-earnings-surprise-point-in-time/)).

## The story in one minute

1. {{results.data.n_reports:,}} earnings reports from {{results.data.n_tickers}} S&P 500 companies. Train on 2020 to 2022 ({{results.split.train.n:,}} reports), test on {{results.split.test.first}} to {{results.split.test.last}} ({{results.split.test.n:,}}). The target: reported EPS beats the consensus by more than 5%.
2. The submitted company ratios take {{results.ratios.max_distinct_per_ticker}} value per company across all quarters: a download-day snapshot, so every past quarter saw the future.
3. The submitted code, re-run here, gives exactly {{results.submitted_rerun.by_test.test_auc:.4f}} when the grid is ranked by test AUC and {{results.submitted_rerun.by_cv.test_auc:.4f}} when ranked by its own cross-validation.
4. With point-in-time features (past surprises, estimate changes, recent returns, sector) and the model chosen on four validation quarters, XGBoost reaches a test AUC of {{results.xgb.test_auc:.4f}}. Last quarter's surprise alone gives {{results.baseline.test_auc:.4f}}.
5. The quarterly top 20 beat at {{results.strategy.top_hit:.1%}} against a {{results.split.test.base_rate:.1%}} base rate, better in {{results.strategy.quarters_top_hit_higher}} of {{results.strategy.n_quarters}} quarters. Their stock move around the report ({{results.strategy.top_ret:+.2%}}) equals everyone else's ({{results.strategy.rest_ret:+.2%}}): the market already prices a predictable beat.

## What I changed from the submitted version

| | Submitted version | This version | Why |
|---|---|---|---|
| Company ratios | from `yfinance.Ticker.info` (today's values) | dropped; features dated before each report | the ratios leaked the future |
| Model choice | best test AUC | best mean AUC over four validation quarters | a clean test |
| Split | comment says 80 / 20 | {{results.submitted_rerun.train_share:.0%}} of rows before the 2023 cut-off, now stated | the comment was wrong |
| Strategy | hit rate above a 0.70 threshold | top 20 per quarter, hit rate and stock reaction | the deck's own trade, measured in returns |

## Results

{{table:models}}

![Beat rate and stock reaction by score decile](figures/fig1_deciles.png)

The submitted grid, re-run:

{{table:submitted}}

The strategy on the test quarters:

{{table:strategy}}

![Stock reaction by test quarter](figures/fig4_quarters.png)

What drives the score (SHAP on test):

![SHAP beeswarm](figures/fig2_shap_beeswarm.png)

## Claims I registered before running anything

{{table:claims}}

{{results.prose.n_hold}} of {{results.prose.n_claims}} hold. c1 and c4 are marked not blind because I had seen the constant ratios and the submitted grid table when I wrote them. c6 fails: picking likely beats does not pick better stock reactions.

## Changes after pre-registration

No setting or claim was changed. Added after the first run: the quarter-by-quarter strategy comparison with t-statistics across quarters, and the beat rate by year.

## What is in the repo

| Path | What it is |
|---|---|
| `notebooks/Earnings_Surprise_Point_in_Time.ipynb` | the write-up: features rebuilt, the saved model rescored, every number checked against the results |
| `src/earn/` | prices, point-in-time features, models and grids, the full run, figures |
| `config.yaml` | every setting and claim, committed before prices were downloaded |
| `paper/targets.json` | the submitted version's reported numbers |
| `reports/results.json`, `reports/*grid*.csv` | everything the run produced |
| `tests/` | unit tests of the timing, lags and folds, and sync tests for the documents |
| `HISTORY.md`, `docs/proposal.md`, `MODEL_CARD.md` | research log, plan, and what the model is for |

## How to run it

```bash
pip install -r requirements.txt
# data/earnings_surprise_dataset.csv is the submitted yfinance pull (config.yaml pins its SHA-256);
# prices are downloaded from yfinance on the first run and cached in data/prices.csv
PYTHONPATH=src python -m earn.run_all
python tools/render.py
python tools/make_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/Earnings_Surprise_Point_in_Time.ipynb
PYTHONPATH=src python -m pytest tests
```

## Limitations

- Survivorship: the companies are those in the S&P 500 on the download day that yfinance still covers.
- yfinance's consensus estimates have no documented vendor or timing.
- The return window is one session; slower drift after the report is not measured, and option payoffs are not tested.
- The yfinance data are not redistributed here.

## Links

- Portfolio: [shubhamozza.github.io/shubhamoza.github.io](https://shubhamozza.github.io/shubhamoza.github.io/)
