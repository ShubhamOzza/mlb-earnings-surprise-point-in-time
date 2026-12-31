"""Baseline, logistic regression and the XGBoost grid, chosen on expanding-window folds inside the training years."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def folds(train: pd.DataFrame, n_valid: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding window: each of the last n_valid quarters is validated on a model fit to all earlier quarters."""
    qs = sorted(train["quarter"].unique())
    out = []
    for q in qs[-n_valid:]:
        tr = np.flatnonzero(train["quarter"].to_numpy() < q)
        va = np.flatnonzero(train["quarter"].to_numpy() == q)
        out.append((tr, va))
    return out


def xgb_model(p: dict, seed: int) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(**p, random_state=seed, eval_metric="logloss", n_jobs=-1, tree_method="hist")


def logit_model(cfg: dict):
    lc = cfg["models"]["logistic"]
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=lc["C"], max_iter=lc["max_iter"]))


def cv_auc(make, X: pd.DataFrame, y: pd.Series, fl) -> list[float]:
    out = []
    for tr, va in fl:
        m = make().fit(X.iloc[tr], y.iloc[tr])
        out.append(roc_auc_score(y.iloc[va], m.predict_proba(X.iloc[va])[:, 1]))
    return out


def grid(cfg: dict):
    g = cfg["models"]["xgb_grid"]
    keys = list(g)
    return [dict(zip(keys, c)) for c in itertools.product(*(g[k] for k in keys))]


def xgb_grid_time(cfg: dict, X, y, fl, Xte, yte) -> pd.DataFrame:
    """Every combination: mean expanding-window AUC (used to choose) and test AUC (reported, never used to choose)."""
    seed = cfg["models"]["seed"]
    rows = []
    for p in grid(cfg):
        a = cv_auc(lambda: xgb_model(p, seed), X, y, fl)
        m = xgb_model(p, seed).fit(X, y)
        rows.append(p | {"cv_auc": float(np.mean(a)), "test_auc": float(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]))})
    return pd.DataFrame(rows)


def submitted_pipeline(cfg: dict, df: pd.DataFrame) -> pd.DataFrame:
    """The submitted grid as it was run: label-encoded sector, rows with more than 3 missing features dropped,
    medians from the whole file, 5-fold shuffled CV on train, and test AUC for every combination."""
    from sklearn.preprocessing import LabelEncoder
    feats = list(cfg["features"]["submitted"])
    d = df.copy()
    d["sector_encoded"] = LabelEncoder().fit_transform(d["sector"].fillna("Unknown"))
    # the submitted code kept rows with at least len(features) - 3 non-missing values counted over the features plus
    # three always-filled columns (target, date, ticker); the same three are carried here so the filter matches
    d = d[feats + ["Y_beat_estimate", "split", "ticker"]].dropna(thresh=len(feats) - 3).reset_index(drop=True)
    for c in feats:
        d[c] = d[c].fillna(d[c].median())
    tr, te = d[d.split == "train"], d[d.split == "test"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg["models"]["seed"])
    rows = []
    for p in grid(cfg):
        m = xgb_model(p, cfg["models"]["seed"])
        a = []
        for i, j in cv.split(tr[feats], tr.Y_beat_estimate):
            m.fit(tr[feats].iloc[i], tr.Y_beat_estimate.iloc[i])
            a.append(roc_auc_score(tr.Y_beat_estimate.iloc[j], m.predict_proba(tr[feats].iloc[j])[:, 1]))
        m.fit(tr[feats], tr.Y_beat_estimate)
        rows.append(p | {"cv_auc": float(np.mean(a)),
                         "test_auc": float(roc_auc_score(te.Y_beat_estimate, m.predict_proba(te[feats])[:, 1])),
                         "n_train": len(tr), "n_test": len(te)})
    return pd.DataFrame(rows)
