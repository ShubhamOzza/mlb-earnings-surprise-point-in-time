# Can a model tell which companies will beat earnings estimates, using only what was known beforehand?

The earnings surprise assignment for Machine Learning for Business (UT Dallas MS FinTech, Spring 2026) asked for a model that scores S&P 500 companies before their earnings reports, a strategy built on the score, and a deck to sell it. My submitted version reported a test AUC of 0.6336, but ten of its fourteen features were today's company ratios copied onto every past quarter, and its model was picked by test AUC. This rebuild (done after submission) uses only features that existed before each report.

Full write-up: [`notebooks/Earnings_Surprise_Point_in_Time.ipynb`](notebooks/Earnings_Surprise_Point_in_Time.ipynb) (project page: [shubhamozza.github.io/mlb-earnings-surprise-point-in-time](https://shubhamozza.github.io/mlb-earnings-surprise-point-in-time/)).

## The story in one minute

1. 2,988 earnings reports from 127 S&P 500 companies. Train on 2020 to 2022 (1,240 reports), test on 2023Q1 to 2026Q2 (1,723). The target: reported EPS beats the consensus by more than 5%.
2. The submitted company ratios take 1 value per company across all quarters: a download-day snapshot, so every past quarter saw the future.
3. The submitted code, re-run here, gives exactly 0.6336 when the grid is ranked by test AUC and 0.6020 when ranked by its own cross-validation.
4. With point-in-time features (past surprises, estimate changes, recent returns, sector) and the model chosen on four validation quarters, XGBoost reaches a test AUC of 0.6646. Last quarter's surprise alone gives 0.6206.
5. The quarterly top 20 beat at 70.7% against a 47.4% base rate, better in 14 of 14 quarters. Their stock move around the report (+0.19%) equals everyone else's (+0.20%): the market already prices a predictable beat.

## What I changed from the submitted version

| | Submitted version | This version | Why |
|---|---|---|---|
| Company ratios | from `yfinance.Ticker.info` (today's values) | dropped; features dated before each report | the ratios leaked the future |
| Model choice | best test AUC | best mean AUC over four validation quarters | a clean test |
| Split | comment says 80 / 20 | 42% of rows before the 2023 cut-off, now stated | the comment was wrong |
| Strategy | hit rate above a 0.70 threshold | top 20 per quarter, hit rate and stock reaction | the deck's own trade, measured in returns |

## Results

| Model | Features | Validation AUC | Test AUC |
|---|---|---|---|
| Last quarter's surprise as the score | 1 | 0.6420 | 0.6206 |
| Logistic regression | point in time | 0.6413 | 0.6037 |
| XGBoost, chosen on validation | point in time | 0.6573 | 0.6646 |
| XGBoost, chosen on validation | submitted (with ratio snapshot) | 0.6663 | 0.6225 |

![Beat rate and stock reaction by score decile](figures/fig1_deciles.png)

The submitted grid, re-run:

|  | Submitted (reported) | Submitted code re-run here |
|---|---|---|
| Model picked by | test AUC | its own 5-fold CV |
| Trees / depth / learning rate / subsample | 100 / 3 / 0.05 / 1.0 | 200 / 3 / 0.05 / 0.8 |
| Test AUC | 0.6336 | 0.6020 |
| Best test AUC in the grid (re-run) |  | 0.6336 |
| Train share of rows | ~80% / ~20% | 42% |

The strategy on the test quarters:

| Group (test quarters) | Reports | Beat by more than 5% | Mean window return | Mean return minus SPY |
|---|---|---|---|---|
| Quarterly top 20 by score | 280 | 70.7% | +0.19% | +0.14% |
| All other reports | 1,443 | 42.9% | +0.20% | +0.15% |

![Stock reaction by test quarter](figures/fig4_quarters.png)

What drives the score (SHAP on test):

![SHAP beeswarm](figures/fig2_shap_beeswarm.png)

## Claims I registered before running anything

| Claim | Statement | Blind | Result |
|---|---|---|---|
| c1 | The submitted ratio features take one value per ticker across all quarters (a snapshot, not point in time) | no | holds |
| c2 | XGBoost on point-in-time features reaches a test AUC of at least 0.60 | yes | holds |
| c3 | XGBoost beats the last-quarter-surprise baseline in test AUC | yes | holds |
| c4 | With the grid chosen on training folds instead of test AUC, the submitted feature set scores below its reported 0.6336 | no | holds |
| c5 | The quarterly top 20 beat by more than 5% at a rate at least 5 points above the test base rate | yes | holds |
| c6 | The quarterly top 20 have a higher mean announcement-window return than the other reports | yes | fails |

5 of 6 hold. c1 and c4 are marked not blind because I had seen the constant ratios and the submitted grid table when I wrote them. c6 fails: picking likely beats does not pick better stock reactions.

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
