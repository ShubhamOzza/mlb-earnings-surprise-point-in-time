# Proposal: the earnings surprise assignment, rebuilt with point-in-time features

## The question

Using only what is known before an earnings report, can a model tell which S&P 500 companies will beat the analyst EPS estimate by more than 5%, and does buying the 20 highest-scoring names each quarter pick up a better stock reaction?

## Where this starts

The submitted version (Spring 2026) pulled 150 S&P 500 names from yfinance, built a target from actual against estimated EPS, and reported a test AUC of 0.6336 with a 62.6% hit rate above a 0.70 threshold. Reading the code turned up three problems:

1. Ten of the fourteen features (P/E, forward P/E, margins, ROE, beta and others) come from `yfinance.Ticker.info`, which returns today's values. Every quarter back to 2014 got the ratios from the download day, so the model saw the future.
2. The grid was ranked by test AUC, so the reported 0.6336 is the best of 16 tries on the test set. By its own cross-validation column, a different model wins, with test AUC 0.602.
3. The code comment says the 2023 cut-off gives about 80% train and 20% test. It gives about 42% and 58%.

The strategy slide talks about buying call options but measures only hit rates.

## Plan

1. Keep the submitted earnings pull (its file is saved; `config.yaml` pins its hash). Convert timestamps from UTC to New York time.
2. Build features that are known before each report: the last four surprises, how often the company beat, the estimate against the last actual and the year-ago actual, recent returns and volatility, and sector.
3. Download daily prices for the same tickers and SPY to place each report and measure the stock's reaction.
4. Keep the 2023 cut-off. Choose models on expanding-window folds inside the training years; score the test period once.
5. Compare a one-feature baseline, logistic regression and the submitted XGBoost grid. Re-run the submitted feature set the honest way as well.
6. Strategy: the 20 highest scores in each test quarter, hit rate and mean stock return around the report.
7. Notebook, README, model card, research log and project page.

## Limits

yfinance's earnings history is what the 127 surviving tickers report today; companies that left the index are missing. No option prices, so the option strategy itself is not tested.
