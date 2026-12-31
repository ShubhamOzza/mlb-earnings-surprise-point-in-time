# Model card: point-in-time earnings surprise model

This card describes the earnings surprise model in this repository, what it was tested on, and where it should not be trusted. The numbers behind each statement are in `README.md` and the notebook.

## What it is

An XGBoost classifier that scores an upcoming earnings report by the chance that reported EPS beats the consensus estimate by more than 5%. Its features are all known before the report: the company's surprise in each of the last four quarters, their mean and the number of beats, the estimate against the last actual and the year-ago actual, the stock's 21- and 63-day returns, 63-day volatility and excess return over SPY, and sector. The settings were chosen on four expanding-window validation quarters in 2022.

## Intended use

- Teaching: point-in-time feature design, honest model choice, and the gap between predicting an event and profiting from it.
- A baseline for work on earnings surprises with public data.

## Out of scope

- Trading. The top-scored reports beat more often but showed no better stock reaction in the test years.
- Companies outside the 127 in the data, or other estimate sources.
- Calibrated probabilities. The training years had a much higher beat rate than the test years, so raw scores run high.

## Data

The submitted version's yfinance pull of report dates, reported EPS and consensus estimates (checked against a registered SHA-256), and yfinance daily adjusted closes for the same tickers and SPY. Reports from 2020 to mid-2026; train before 2023, test from 2023.

## Evaluation

Test AUC against a one-feature baseline and logistic regression; beat rate and stock reaction by score decile; a quarterly top-20 strategy with beat rate and mean return over the report window. Six claims were committed before prices were downloaded.

## Limitations

- Survivorship: only companies in the index on the download day.
- yfinance estimates have no documented vendor or timing.
- One ticker has no price history under its current symbol.
