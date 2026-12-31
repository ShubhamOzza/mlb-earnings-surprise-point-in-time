"""Features, the honest re-run of the submitted grid, baseline, logistic regression, XGBoost grid, SHAP and the
quarterly top-20 strategy; writes reports/results.json and the figures.

    PYTHONPATH=src python -m earn.run_all
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from . import features as F, figures as G, models as M
from .config import ROOT, load_config, load_targets
from .prices import load_or_download


def main() -> None:
    cfg, tg = load_config(), load_targets()
    tgt = cfg["data"]["target"]
    px = load_or_download(cfg)
    full = F.build(cfg, px)
    res = {"data": {"prices_sha256": F.sha256("data/prices.csv"), "n_tickers": int(full.ticker.nunique()),
                    "n_reports": len(full), "price_tickers_missing": [c for c in px.columns if px[c].isna().all()],
                    "timing": full.timing.value_counts().to_dict()}}

    # c1: are the submitted ratios point in time?
    per = full.groupby("ticker")[F.RATIOS].nunique()
    res["ratios"] = {"max_distinct_per_ticker": int(per.max().max()), "share_tickers_constant": float((per <= 1).all(axis=1).mean())}

    # the submitted pipeline, choosing by its own CV column instead of test AUC
    sub = M.submitted_pipeline(cfg, full)
    sub.to_csv(ROOT / "reports" / "submitted_grid_rerun.csv", index=False)
    i_cv, i_te = int(sub.cv_auc.idxmax()), int(sub.test_auc.idxmax())
    res["submitted_rerun"] = {"n_train": int(sub.n_train[0]), "n_test": int(sub.n_test[0]),
                              "train_share": float(sub.n_train[0] / (sub.n_train[0] + sub.n_test[0])),
                              "by_test": sub.loc[i_te].drop(["n_train", "n_test"]).to_dict(),
                              "by_cv": sub.loc[i_cv].drop(["n_train", "n_test"]).to_dict()}

    df = full[full.date_ny.dt.year >= cfg["data"]["min_year"]].reset_index(drop=True)
    tr, te = df[df.split == "train"].reset_index(drop=True), df[df.split == "test"].reset_index(drop=True)
    ytr, yte = tr[tgt], te[tgt]
    fl = M.folds(tr, 4)
    res["by_year"] = {str(y): float(v) for y, v in df.groupby(df.date_ny.dt.year)[tgt].mean().items()}
    res["split"] = {"train": {"n": len(tr), "base_rate": float(ytr.mean()), "first": tr.quarter.min(), "last": tr.quarter.max()},
                    "test": {"n": len(te), "base_rate": float(yte.mean()), "first": te.quarter.min(), "last": te.quarter.max()},
                    "folds": [{"valid_quarter": tr.quarter.iloc[va[0]], "n_fit": len(t), "n_valid": len(va)} for t, va in fl]}

    pit = F.pit_columns(df)
    # baseline: last quarter's surprise as the score (missing -> median of train)
    med = tr["surprise_lag1"].median()
    b_tr = tr["surprise_lag1"].fillna(med)
    b_te = te["surprise_lag1"].fillna(med)
    res["baseline"] = {"cv_auc": float(np.mean([roc_auc_score(ytr.iloc[va], b_tr.iloc[va]) for _, va in fl])),
                       "test_auc": float(roc_auc_score(yte, b_te))}

    lg_cv = M.cv_auc(lambda: M.logit_model(cfg), tr[pit], ytr, fl)
    lg = M.logit_model(cfg).fit(tr[pit], ytr)
    s_lg = lg.predict_proba(te[pit])[:, 1]
    res["logistic"] = {"cv_auc": float(np.mean(lg_cv)), "test_auc": float(roc_auc_score(yte, s_lg)),
                       "coef": dict(zip(pit, map(float, lg[-1].coef_[0])))}

    gx = M.xgb_grid_time(cfg, tr[pit], ytr, fl, te[pit], yte)
    gx.to_csv(ROOT / "reports" / "xgb_grid.csv", index=False)
    j = int(gx.cv_auc.idxmax())
    best = {k: (int(gx.loc[j, k]) if k in ("n_estimators", "max_depth") else float(gx.loc[j, k])) for k in cfg["models"]["xgb_grid"]}
    xf = M.xgb_model(best, cfg["models"]["seed"]).fit(tr[pit], ytr)
    with open(ROOT / "reports" / "xgb_final.pkl", "wb") as f:
        pickle.dump(xf, f)
    s_x = xf.predict_proba(te[pit])[:, 1]
    res["xgb"] = {"params": best, "cv_auc": float(gx.loc[j, "cv_auc"]), "test_auc": float(roc_auc_score(yte, s_x)),
                  "grid_best_test": float(gx.test_auc.max()), "grid_worst_test": float(gx.test_auc.min()),
                  "train_auc": float(roc_auc_score(ytr, xf.predict_proba(tr[pit])[:, 1]))}

    # the submitted feature set under the same honest protocol (point-in-time rows, expanding folds, train medians)
    sf = [c for c in cfg["features"]["submitted"] if c != "sector_encoded"] + [c for c in pit if c.startswith("sector_")]
    gs = M.xgb_grid_time(cfg, tr[sf], ytr, fl, te[sf], yte)
    k = int(gs.cv_auc.idxmax())
    res["submitted_features_honest"] = {"cv_auc": float(gs.loc[k, "cv_auc"]), "test_auc": float(gs.loc[k, "test_auc"])}

    # SHAP from XGBoost's own TreeSHAP on test
    contrib = xf.get_booster().predict(xgb.DMatrix(te[pit]), pred_contribs=True)[:, :-1]
    rank = pd.Series(np.abs(contrib).mean(0), index=pit).sort_values(ascending=False)
    res["shap_top"] = rank.head(10).to_dict()
    top = rank.index[0]

    # strategy: quarterly top 20 by the final model's score
    te = te.assign(score=s_x)
    n = 20
    te["top"] = te.groupby("quarter")["score"].rank(ascending=False, method="first") <= n
    q = te.groupby(["quarter", "top"]).agg(hit=(tgt, "mean"), ret=("window_return", "mean"), n=(tgt, "size")).unstack("top")
    diff_hit = (q["hit"][True] - q["hit"][False]).dropna()
    diff_ret = (q["ret"][True] - q["ret"][False]).dropna()
    res["strategy"] = {
        "n_quarters": int(te.quarter.nunique()), "n_top": int(te.top.sum()),
        "top_hit": float(te.loc[te.top, tgt].mean()), "rest_hit": float(te.loc[~te.top, tgt].mean()),
        "top_ret": float(te.loc[te.top, "window_return"].mean()), "rest_ret": float(te.loc[~te.top, "window_return"].mean()),
        "all_ret": float(te["window_return"].mean()),
        "top_excess": float((te.loc[te.top, "window_return"] - te.loc[te.top, "window_return_spy"]).mean()),
        # added after the first run: quarter-by-quarter differences and their t-statistics across quarters
        "quarters_top_hit_higher": int((diff_hit > 0).sum()), "quarters_top_ret_higher": int((diff_ret > 0).sum()),
        "t_hit": float(diff_hit.mean() / (diff_hit.std(ddof=1) / np.sqrt(len(diff_hit)))),
        "t_ret": float(diff_ret.mean() / (diff_ret.std(ddof=1) / np.sqrt(len(diff_ret)))),
        "by_quarter": {qq: {"top_hit": float(q["hit"][True][qq]), "rest_hit": float(q["hit"][False][qq]),
                            "top_ret": float(q["ret"][True][qq]), "rest_ret": float(q["ret"][False][qq])} for qq in q.index}}
    # deciles of score on test (ranking check)
    te["decile"] = pd.qcut(te["score"].rank(method="first"), 10, labels=False) + 1
    res["deciles"] = {int(d): {"hit": float(v[tgt].mean()), "ret": float(v["window_return"].mean())} for d, v in te.groupby("decile")}

    st, sub_r = res["strategy"], res["submitted_rerun"]
    cl = {"c1": res["ratios"]["share_tickers_constant"] == 1.0,
          "c2": res["xgb"]["test_auc"] >= 0.60,
          "c3": res["xgb"]["test_auc"] > res["baseline"]["test_auc"],
          "c4": sub_r["by_cv"]["test_auc"] < tg["submitted"]["test_auc"],
          "c5": st["top_hit"] - res["split"]["test"]["base_rate"] >= 0.05,
          "c6": st["top_ret"] > st["rest_ret"]}
    res["claims"] = {c: {"text": cfg["claims"][c]["text"], "blind": cfg["claims"][c]["blind"], "holds": bool(v)} for c, v in cl.items()}

    a = lambda x: f"{x:.4f}"
    res["tables"] = {
        "models": {"columns": ["Model", "Features", "Validation AUC", "Test AUC"], "rows": [
            {"Model": "Last quarter's surprise as the score", "Features": "1", "Validation AUC": a(res["baseline"]["cv_auc"]), "Test AUC": a(res["baseline"]["test_auc"])},
            {"Model": "Logistic regression", "Features": "point in time", "Validation AUC": a(res["logistic"]["cv_auc"]), "Test AUC": a(res["logistic"]["test_auc"])},
            {"Model": "XGBoost, chosen on validation", "Features": "point in time", "Validation AUC": a(res["xgb"]["cv_auc"]), "Test AUC": a(res["xgb"]["test_auc"])},
            {"Model": "XGBoost, chosen on validation", "Features": "submitted (with ratio snapshot)", "Validation AUC": a(res["submitted_features_honest"]["cv_auc"]), "Test AUC": a(res["submitted_features_honest"]["test_auc"])},
        ]},
        "submitted": {"columns": ["", "Submitted (reported)", "Submitted code re-run here"], "rows": [
            {"": "Model picked by", "Submitted (reported)": "test AUC", "Submitted code re-run here": "its own 5-fold CV"},
            {"": "Trees / depth / learning rate / subsample", "Submitted (reported)": f"{tg['submitted']['best']['n_estimators']} / {tg['submitted']['best']['max_depth']} / {tg['submitted']['best']['learning_rate']} / {tg['submitted']['best']['subsample']}",
             "Submitted code re-run here": f"{int(sub_r['by_cv']['n_estimators'])} / {int(sub_r['by_cv']['max_depth'])} / {sub_r['by_cv']['learning_rate']} / {sub_r['by_cv']['subsample']}"},
            {"": "Test AUC", "Submitted (reported)": a(tg["submitted"]["test_auc"]), "Submitted code re-run here": a(sub_r["by_cv"]["test_auc"])},
            {"": "Best test AUC in the grid (re-run)", "Submitted (reported)": "", "Submitted code re-run here": a(sub_r["by_test"]["test_auc"])},
            {"": "Train share of rows", "Submitted (reported)": tg["submitted"]["split_comment"], "Submitted code re-run here": f"{sub_r['train_share']:.0%}"},
        ]},
        "strategy": {"columns": ["Group (test quarters)", "Reports", "Beat by more than 5%", "Mean window return", "Mean return minus SPY"], "rows": [
            {"Group (test quarters)": "Quarterly top 20 by score", "Reports": f"{st['n_top']:,}", "Beat by more than 5%": f"{st['top_hit']:.1%}", "Mean window return": f"{st['top_ret']:+.2%}", "Mean return minus SPY": f"{st['top_excess']:+.2%}"},
            {"Group (test quarters)": "All other reports", "Reports": f"{len(te) - st['n_top']:,}", "Beat by more than 5%": f"{st['rest_hit']:.1%}", "Mean window return": f"{st['rest_ret']:+.2%}", "Mean return minus SPY": f"{(te.loc[~te.top, 'window_return'] - te.loc[~te.top, 'window_return_spy']).mean():+.2%}"},
        ]},
        "claims": {"columns": ["Claim", "Statement", "Blind", "Result"], "rows": [
            {"Claim": c, "Statement": v["text"], "Blind": "yes" if v["blind"] else "no", "Result": "holds" if v["holds"] else "fails"} for c, v in res["claims"].items()]},
    }
    res["prose"] = {"n_claims": len(cl), "n_hold": int(sum(cl.values())), "top_feature": top,
                    "lift_hit": st["top_hit"] - res["split"]["test"]["base_rate"],
                    "xgb_minus_baseline": res["xgb"]["test_auc"] - res["baseline"]["test_auc"],
                    "ratios_gain": res["submitted_features_honest"]["test_auc"] - res["xgb"]["test_auc"]}
    res["figures"] = G.make_all(res, te, contrib, pit, gx)
    (ROOT / "reports" / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8", newline="\n")
    print(json.dumps({c: v["holds"] for c, v in res["claims"].items()}))


if __name__ == "__main__":
    main()
