"""Write notebooks/Earnings_Surprise_Point_in_Time.ipynb (executed afterwards with nbconvert).

The notebook rebuilds the features, reloads the saved final model, recomputes its test AUC and the strategy numbers,
and checks each against reports/results.json. Prose numbers are {{tokens}} rendered by tools/render.py.

    python tools/make_notebook.py           write the notebook
    python tools/make_notebook.py --check   exit 1 if the notebook's text is out of date (used by the tests)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

OUT = ROOT / "notebooks" / "Earnings_Surprise_Point_in_Time.ipynb"

CELLS = [
("md", """# Can a model tell which companies will beat earnings estimates, using only what was known beforehand?

The earnings surprise assignment for Machine Learning for Business (UT Dallas, Spring 2026) asked for a model that
scores S&P 500 companies before their earnings reports, a trading strategy built on the score, and the slides to sell
it. My submitted version reported a test AUC of {{targets.submitted.test_auc:.4f}}. Two things in it were wrong: ten of
its fourteen features were today's company ratios copied onto every past quarter, and its best model was picked by
test AUC. This notebook rebuilds it with features that existed before each report.

Short version. With point-in-time features, XGBoost reaches a test AUC of {{results.xgb.test_auc:.4f}}, higher than the
submitted number, and the quarterly top 20 beat the estimate by more than 5% at {{results.strategy.top_hit:.1%}} against
a test base rate of {{results.split.test.base_rate:.1%}}. The stock market had already seen it coming: the top 20's
average stock move around the report ({{results.strategy.top_ret:+.2%}}) is the same as everyone else's
({{results.strategy.rest_ret:+.2%}}). Predicting a beat is possible. Making money from the prediction, with stocks at
least, is not shown here.

Main results.

* {{results.data.n_reports:,}} earnings reports from {{results.data.n_tickers}} S&P 500 companies; train 2020 to 2022
  ({{results.split.train.n:,}} reports), test {{results.split.test.first}} to {{results.split.test.last}}
  ({{results.split.test.n:,}}).
* The submitted code, re-run here, gives exactly its reported {{results.submitted_rerun.by_test.test_auc:.4f}} when the
  grid is ranked by test AUC, and {{results.submitted_rerun.by_cv.test_auc:.4f}} when ranked by its own cross-validation.
* Test AUC: last quarter's surprise alone {{results.baseline.test_auc:.4f}}, logistic regression
  {{results.logistic.test_auc:.4f}}, XGBoost {{results.xgb.test_auc:.4f}}. The submitted feature set under the same
  honest protocol: {{results.submitted_features_honest.test_auc:.4f}}.
* {{results.prose.n_hold}} of the {{results.prose.n_claims}} claims I registered before running anything hold."""),

("md", """## 0. Setup

The code is in `src/earn/`. `python -m earn.run_all` builds the features, re-runs the submitted grid, fits the
baseline, logistic regression and XGBoost grid, runs the strategy and writes `reports/results.json` and the figures.
This cell loads the stored results and defines three helpers: a stored table, a stored figure, and a check that a
number computed here equals the stored one."""),

("code", """import json, pickle, sys
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Image, display
from sklearn.metrics import roc_auc_score

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from earn import features as F, models as M
from earn.config import load_config
from earn.prices import load_or_download

cfg = load_config()
res = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))
pd.set_option("display.width", 170)
pd.set_option("display.max_colwidth", None)

def tab(name):
    t = res["tables"][name]
    return pd.DataFrame(t["rows"], columns=t["columns"])

def fig(name):
    display(Image(str(ROOT / "figures" / name)))

def same(a, b, tol=1e-9):
    assert np.isclose(a, b, rtol=tol, atol=tol), (a, b)"""),

("md", """## 1. The assignment, and where I left off

The assignment, as the slide headings of my deck show it: describe the model's output, the strategy and the business
case; show the raw data; define the target; explain two features; build an XGBoost model with a time-based split, a
performance metric and a grid search; show SHAP summary and dependence plots; and choose a threshold for the strategy.

My submitted notebook sampled 150 S&P 500 companies, pulled each one's earnings history (report date, reported EPS,
consensus estimate) and a set of company ratios from yfinance, and trained XGBoost on 2014 to 2022 to predict 2023
onwards. Reading it again, I found three problems:

| | Submitted version | This version | Why |
|---|---|---|---|
| Company ratios | P/E, forward P/E, margins, ROE, debt to equity, growth, beta, current ratio from `Ticker.info` | dropped; replaced by features dated before each report | `Ticker.info` returns today's values, so every past quarter saw the future |
| Model choice | the grid's best test AUC | the best mean AUC over four validation quarters inside the training years | a model picked on the test set has no clean test left |
| Train and test sizes | the code comment says about 80 / 20 | {{results.submitted_rerun.train_share:.0%}} of rows are before the 2023 cut-off | the comment was never checked |
| Strategy | hit rate above a 0.70 threshold | the 20 highest scores each quarter, hit rate and the stock's move around the report | the deck proposed buying the top 20 each quarter; a hit rate says nothing about returns |

I keep the submitted earnings pull: its file is saved and `config.yaml` pins its hash, so the target and the companies
are the same in both versions."""),

("md", """## 2. Design choices

| Choice | What I did | Why |
|---|---|---|
| Target | actual EPS above the estimate by more than 5% (kept from the submission) | the deck's definition; comparable across versions |
| Report timing | timestamps converted from UTC to New York; before 9:30 counts as before the open, after 16:00 as after the close | the stock can only react at the next session, and the price features must stop before the news |
| History features | surprise % in each of the last four quarters, their mean, the number of beats, the estimate against the last actual and the year-ago actual | all known on the day before the report |
| Price features | return over 21 and 63 trading days, 63-day volatility, 63-day return minus SPY, all ending at the last close before the news | the market's own view before the report |
| Years | 2020 onwards; the few earlier reports only feed the lags | before 2020 most companies have no rows |
| Split | train before 2023, test from 2023 | the submitted cut-off, so the versions compare |
| Model choice | expanding window: validate on each of the last four training quarters with a model fit to all earlier quarters | it mimics using the model on the next quarter |
| Baseline | last quarter's surprise as the score | the simplest rule an analyst would try; the deck itself called it the top feature |
| Strategy | top 20 scores in each test quarter | the deck's own proposal |
| Return window | last close before the news to the first close after it | the stock's reaction to the report itself |

All of these and the six claims in section 13 were committed in `config.yaml` before prices were downloaded or any
model was fitted."""),

("md", """## 3. The data

I load the earnings file, check its hash, place each report before the open, during the session or after the close,
and build every feature. The prices come from yfinance and are cached in `data/prices.csv`."""),

("code", """px = load_or_download(cfg)
full = F.build(cfg, px)
same(len(full), res["data"]["n_reports"])
print(full.ticker.nunique(), "companies,", len(full), "reports")
print(full.timing.value_counts().to_dict())
print("tickers with no price history:", res["data"]["price_tickers_missing"])
full[["ticker", "ts_ny", "timing", "estimated_eps", "actual_eps", "Y_beat_estimate", "t0", "t1", "window_return"]].head(6)"""),

("md", """Most reports come before the open ({{results.data.timing.before_open:,}}) or after the close
({{results.data.timing.after_close:,}}); {{results.data.timing.during}} fall inside the session. The first rows show the
point of the timing step: Abbott reports at 7:00 in New York, so the reaction runs from the previous day's close to
that day's close. One ticker ({{results.data.price_tickers_missing.0}}) has no price history on yfinance under its
current symbol, so its reports keep missing price features and drop out of the return measures."""),

("code", """df = full[full.date_ny.dt.year >= cfg["data"]["min_year"]].reset_index(drop=True)
tr, te = df[df.split == "train"].reset_index(drop=True), df[df.split == "test"].reset_index(drop=True)
tgt = cfg["data"]["target"]
same(tr[tgt].mean(), res["split"]["train"]["base_rate"]); same(te[tgt].mean(), res["split"]["test"]["base_rate"])
print({y: round(v, 3) for y, v in res["by_year"].items()})
pd.DataFrame(res["split"]["folds"])"""),

("md", """The beat rate falls from {{results.split.train.base_rate:.1%}} in the training years to
{{results.split.test.base_rate:.1%}} in the test years. The drop comes from 2020 and 2021, when
{{results.by_year.2020:.0%}} and {{results.by_year.2021:.0%}} of reports beat by more than 5%; from 2022 on the rate stays
between {{results.by_year.2026:.0%}} and {{results.by_year.2024:.0%}} (the cell below prints every year). A model trained
on those years starts too optimistic. AUC ignores that shift because it
only measures ranking; a fixed probability threshold, like the submitted 0.70, does not. The four validation quarters
are the four quarters of 2022."""),

("md", """## 4. The ratio snapshot

The first check is the one that started the rebuild: does each company's P/E, ROE, beta and so on change from quarter to
quarter in the submitted data?"""),

("code", """per = full.groupby("ticker")[F.RATIOS].nunique()
same(per.max().max(), res["ratios"]["max_distinct_per_ticker"])
per.describe().loc[["min", "max"]]"""),

("md", """Every ratio takes {{results.ratios.max_distinct_per_ticker}} value per company across all its quarters. They
are the values on the day I downloaded them, and the model was asked to predict a 2021 report with a 2026 P/E. Besides
leaking the future, a constant per company works as a company label: the model can learn which companies beat often
in 2020 to 2022 and carry that forward."""),

("md", """## 5. Re-running the submitted grid

Before building anything new, I run the submitted grid code on the submitted data, with its preprocessing unchanged,
and look at both of its columns: the 5-fold cross-validated AUC on the training years and the test AUC."""),

("code", """sub = pd.read_csv(ROOT / "reports" / "submitted_grid_rerun.csv")
print(sub.sort_values("test_auc", ascending=False).head(4).to_string(index=False))
tab("submitted")"""),

("md", """The re-run reproduces the submitted number exactly: ranked by test AUC, the best model scores
{{results.submitted_rerun.by_test.test_auc:.4f}}. Ranked by the cross-validation column, which is what the grid was for,
a different model wins and scores {{results.submitted_rerun.by_cv.test_auc:.4f}} on test. And the split is
{{results.submitted_rerun.train_share:.0%}} train, not the 80% the comment claims."""),

("md", """## 6. Point-in-time features

The features below exist on the day before each report. The missing shares are highest for the older lags, because most
companies' histories start in 2020."""),

("code", """pit = F.pit_columns(df)
print(len(pit), "features")
pd.DataFrame({"missing in train": tr[pit].isna().mean(), "train mean": tr[pit].mean()}).round(3).head(13)"""),

("md", """Missing values stay missing for XGBoost, which learns a direction for them, and are filled with training medians
for logistic regression."""),

("md", """## 7. Baseline and logistic regression

The baseline scores each report by the company's surprise last quarter. Logistic regression uses all point-in-time
features, standardised."""),

("code", """med = tr["surprise_lag1"].median()
same(roc_auc_score(te[tgt], te["surprise_lag1"].fillna(med)), res["baseline"]["test_auc"])
coef = pd.Series(res["logistic"]["coef"]).sort_values()
print(coef.round(3).to_string())"""),

("md", """The one-feature baseline already reaches a test AUC of {{results.baseline.test_auc:.4f}}. Earnings surprises
persist: a company that beat last quarter tends to beat again. Logistic regression reaches
{{results.logistic.test_auc:.4f}}, below the baseline, which suggests the relationships are not straight lines (the
dependence plot in section 10 shows a step)."""),

("md", """## 8. XGBoost grid

The submitted grid: 100 or 200 trees, depth 3 or 5, learning rate 0.05 or 0.1, subsample 0.8 or 1.0. Each combination
gets a mean AUC over the four validation quarters; the test AUC is recorded for the figure but plays no part in the
choice."""),

("code", """gx = pd.read_csv(ROOT / "reports" / "xgb_grid.csv")
print(gx.sort_values("cv_auc", ascending=False).round(4).to_string(index=False))
fig("fig5_grid.png")"""),

("md", """The chosen model has {{results.xgb.params.n_estimators}} trees, depth {{results.xgb.params.max_depth}}, learning
rate {{results.xgb.params.learning_rate}} and subsample {{results.xgb.params.subsample}}. Across the 16 models the test
AUC runs from {{results.xgb.grid_worst_test:.4f}} to {{results.xgb.grid_best_test:.4f}}, so even the worst point-in-time
model is about level with the submitted model picked on test. The validation AUC is a noisy guide (four quarters of
about {{results.split.folds.3.n_valid}} reports each), which is why the chosen model is not the test-best one; that is the price of an honest
choice."""),

("md", """## 9. The final model on the test years

I reload the saved model, score the test years once, and check the AUC. Then the reports are cut into ten score deciles
to see whether the ranking holds across the range, for beats and for the stock's reaction."""),

("code", """xf = pickle.load(open(ROOT / "reports" / "xgb_final.pkl", "rb"))
s = xf.predict_proba(te[pit])[:, 1]
same(roc_auc_score(te[tgt], s), res["xgb"]["test_auc"], 1e-6)
print(f"test AUC {roc_auc_score(te[tgt], s):.4f}; train AUC {res['xgb']['train_auc']:.4f}")
fig("fig1_deciles.png")
tab("models")"""),

("md", """The test AUC is {{results.xgb.test_auc:.4f}}, {{results.prose.xgb_minus_baseline:.3f}} above the baseline. The
beat rate climbs from {{results.deciles.1.hit:.0%}} in the lowest decile to {{results.deciles.10.hit:.0%}} in the
highest, so the score ranks well across the whole range. The training AUC ({{results.xgb.train_auc:.2f}}) is far above
the test AUC; with {{results.split.train.n:,}} training reports, XGBoost memorises much of the training years even at depth 3, and the
validation folds are what keep the choice honest.

The submitted feature set, run through the same protocol, reaches {{results.submitted_features_honest.test_auc:.4f}},
{{results.prose.ratios_gain:.3f}} against the point-in-time features. Once the choice is made honestly, the ratio
snapshot makes the model worse.

In the right panel, the stock's average move around the report has no pattern across deciles. The model
ranks beats, but the market's reaction does not line up with the ranking."""),

("md", """## 10. SHAP: what drives the score

SHAP values from XGBoost's own TreeSHAP split each test report's score into one contribution per feature. The beeswarm
ranks the ten largest; the dependence plot shows the top one in detail."""),

("code", """fig("fig2_shap_beeswarm.png")
fig("fig3_shap_dependence.png")
print(pd.Series(res["shap_top"]).round(3).to_string())"""),

("md", """Last quarter's surprise leads by a wide margin. The dependence plot shows a step rather than a line: below
about zero the contribution is strongly negative, and it turns positive once last quarter's beat clears roughly the same
5% bar the target uses. That step is what logistic regression cannot draw, and it explains most of the gap between the
two models.

The 63-day return comes second: stocks that rose in the three months before the report are more likely to beat. A high
EPS estimate lowers the score, probably because a 5% beat is a larger absolute amount when the estimate is large.
The 63-day return and the 63-day excess return over SPY move together, so their opposite colours in the beeswarm
should be read as a pair, not as two separate effects."""),

("md", """## 11. Strategy

The deck proposed buying the 20 highest-scoring companies each quarter. For each test quarter I take the 20 highest
scores, then compare their beat rate and their stock's move around the report with all other reports in that
quarter."""),

("code", """te = te.assign(score=s)
te["top"] = te.groupby("quarter")["score"].rank(ascending=False, method="first") <= 20
same(te.loc[te.top, tgt].mean(), res["strategy"]["top_hit"]); same(te.loc[te.top, "window_return"].mean(), res["strategy"]["top_ret"])
tab("strategy")"""),

("code", """fig("fig4_quarters.png")
print({k: round(v, 2) for k, v in res["strategy"].items() if k.startswith("t_") or k.startswith("quarters")})"""),

("md", """The top 20 beat by more than 5% at {{results.strategy.top_hit:.1%}}, {{results.prose.lift_hit:.1%}} above the
test base rate, and they beat more often than the rest in {{results.strategy.quarters_top_hit_higher}} of
{{results.strategy.n_quarters}} quarters (t-statistic across quarters {{results.strategy.t_hit:.1f}}). The prediction
works.

The trade does not. The top 20's average move over the report window is {{results.strategy.top_ret:+.2%}}, against
{{results.strategy.rest_ret:+.2%}} for the rest; they did better in only {{results.strategy.quarters_top_ret_higher}} of
{{results.strategy.n_quarters}} quarters, and the t-statistic is {{results.strategy.t_ret:.2f}}. The features the model
uses (past surprises, recent returns) are public, so the market prices a likely beat before the report, and the
announcement adds little news on average. The quarter-by-quarter comparison and its t-statistics were added after the
first run.

I did not test the option version of the strategy: there are no option prices in this data, and options on a stock
whose move is already priced in would carry that price in their premium too."""),

("md", """## 12. The registered claims

The six claims were written in `config.yaml` before prices were downloaded or any model fitted. Two are marked not
blind: I had already seen the constant ratios (c1) and the cross-validation column of the submitted grid table (c4)
when I wrote them."""),

("code", """tab("claims")"""),

("md", """{{results.prose.n_hold}} of {{results.prose.n_claims}} hold. The one that fails, c6, is the finding that matters
most for the business case: picking likely beats does not pick better stock reactions."""),

("md", """## 13. Re-evaluation

What holds. Earnings beats are predictable from public, point-in-time information: test AUC
{{results.xgb.test_auc:.4f}}, a beat rate of {{results.strategy.top_hit:.0%}} for the top 20 against
{{results.split.test.base_rate:.0%}} overall, and a clean climb across deciles. The submitted test AUC was real in the
sense that the code produces it, but it was the best of 16 tries on the test set.

What does not. The submitted company ratios, which carried today's values into the past and lowered the honest test AUC.
The submitted strategy's implied promise: its 0.70 threshold was a hit-rate argument, and the stock reaction shows
no edge.

Why, in order of size. First, the market already prices predictable beats; this decides whether the project has a
business case at all. Second, the choice protocol: ranking by test AUC moved the submitted headline from
{{results.submitted_rerun.by_cv.test_auc:.4f}} to {{results.submitted_rerun.by_test.test_auc:.4f}}. Third, the base rate
shift from the training to the test years, which AUC hides but any fixed probability threshold would not.

What I got wrong in the plan. I expected the stock reaction to follow the beat rate (c6). Against my proposal, everything
planned was done; the additions after the first run are the quarter-by-quarter comparison and t-statistics, each labelled
where it appears.

Limits. The universe is the 127 companies in the index on the download day that yfinance still covers, so companies that
left the index are missing (survivorship). The estimates are yfinance's consensus, whose vendor and timing are not
documented. The return window is one session, so a slower drift after the report is not measured."""),

("md", """## 14. Wrap up

Yes, with only what was known beforehand, a model can tell which companies are more likely to beat their estimates:
XGBoost on past surprises, estimate changes and recent returns reaches a test AUC of {{results.xgb.test_auc:.4f}}, better
than the submitted model that had seen the future. But the stock market knows it too. The quarterly top 20 beat far more
often and moved no more than anyone else on the day, so the strategy in my deck would need information the market does
not already have, or a different instrument, before it could make money."""),
]


def build(ctx: dict) -> nbf.NotebookNode:
    cells = []
    for kind, text in CELLS:
        if kind == "md":
            cells.append(nbf.v4.new_markdown_cell(render_text(text, ctx)))
        else:
            cells.append(nbf.v4.new_code_cell(text))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def markdown_of(nb) -> list[str]:
    return [c["source"] for c in nb["cells"] if c["cell_type"] == "markdown"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    nb = build(load_context(ROOT))
    if args.check:
        current = nbf.read(OUT, as_version=4) if OUT.exists() else None
        if current is None or markdown_of(current) != markdown_of(nb):
            print("out of date:", OUT.relative_to(ROOT))
            sys.exit(1)
        print("up to date")
    else:
        OUT.parent.mkdir(exist_ok=True)
        nbf.write(nb, OUT)
        print(OUT.relative_to(ROOT))
