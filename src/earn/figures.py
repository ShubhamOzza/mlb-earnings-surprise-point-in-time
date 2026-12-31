"""Figures for the earnings surprise project, written to figures/ and docs/figures/."""
from __future__ import annotations

import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import vizstyle as V  # noqa: E402
from .config import ROOT  # noqa: E402


def _save(fig, name):
    p = ROOT / "figures" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p)
    plt.close(fig)
    (ROOT / "docs" / "figures").mkdir(parents=True, exist_ok=True)
    shutil.copy(p, ROOT / "docs" / "figures" / name)
    return f"figures/{name}"


def deciles(res):
    d = res["deciles"]
    k = sorted(d, key=int)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
    ax[0].bar([str(x) for x in k], [100 * d[x]["hit"] for x in k], color=V.SERIES[0], width=0.7)
    ax[0].axhline(100 * res["split"]["test"]["base_rate"], color=V.NEUTRAL, ls="--", lw=1, label="test base rate")
    ax[0].set_ylabel("share beating by more than 5%, %")
    ax[0].set_title("Beat rate by score decile (test)")
    ax[0].legend(loc="upper left")
    ax[1].bar([str(x) for x in k], [100 * d[x]["ret"] for x in k], color=V.SERIES[1], width=0.7)
    ax[1].axhline(0, color=V.INK_2, lw=0.8)
    ax[1].set_ylabel("mean window return, %")
    ax[1].set_title("Stock reaction by score decile (test)")
    for a in ax:
        a.set_xlabel("score decile (10 = highest score)")
    fig.tight_layout()
    return _save(fig, "fig1_deciles.png")


def beeswarm(contrib, X, names, k=10):
    order = np.argsort(-np.abs(contrib).mean(0))[:k]
    rng = np.random.default_rng(0)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("v", [V.SERIES[0], "#d9d9d9", V.SERIES[1]])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for row, j in enumerate(order):
        yy = k - 1 - row
        x, v = contrib[:, j], X[:, j].astype(float)
        ok = ~np.isnan(v)
        rank = np.full(len(v), np.nan)
        rank[ok] = np.argsort(np.argsort(v[ok])) / max(ok.sum() - 1, 1)
        ax.scatter(x[~ok], yy + rng.normal(0, 0.1, (~ok).sum()), s=6, color=V.NEUTRAL, alpha=0.5, linewidths=0)
        ax.scatter(x[ok], yy + rng.normal(0, 0.1, ok.sum()), s=6, c=rank[ok], cmap=cmap, vmin=0, vmax=1, alpha=0.75, linewidths=0)
    ax.axvline(0, color=V.INK_2, lw=0.8)
    ax.set_yticks(range(k), [names[j] for j in order][::-1])
    ax.set_xlabel("SHAP value (contribution to the log-odds of a beat)")
    ax.set_title("What drives the score, test period (blue = low value, orange = high, grey = missing)")
    ax.grid(axis="y", visible=False)
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(cmap=cmap), ax=ax, pad=0.01, ticks=[0, 1])
    cb.ax.set_yticklabels(["low", "high"])
    return _save(fig, "fig2_shap_beeswarm.png")


def dependence(contrib, X, names, top):
    j = names.index(top)
    v = X[:, j].astype(float)
    ok = ~np.isnan(v)
    lo, hi = np.nanpercentile(v, [1, 99])
    keep = ok & (v >= lo) & (v <= hi)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(v[keep], contrib[keep, j], s=9, color=V.SERIES[0], alpha=0.6, linewidths=0)
    ax.axhline(0, color=V.INK_2, lw=0.8)
    ax.set_xlabel(f"{top} (1st to 99th percentile shown)")
    ax.set_ylabel("SHAP value")
    ax.set_title(f"SHAP dependence: {top}")
    return _save(fig, "fig3_shap_dependence.png")


def quarters(res):
    bq = res["strategy"]["by_quarter"]
    qs = sorted(bq)
    x = np.arange(len(qs))
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.bar(x - 0.2, [100 * bq[q]["top_ret"] for q in qs], width=0.38, color=V.SERIES[0], label="quarterly top 20")
    ax.bar(x + 0.2, [100 * bq[q]["rest_ret"] for q in qs], width=0.38, color=V.NEUTRAL, label="all other reports")
    ax.axhline(0, color=V.INK_2, lw=0.8)
    ax.set_xticks(x, qs, rotation=45, ha="right")
    ax.set_ylabel("mean window return, %")
    ax.set_title("Stock reaction around the report, by test quarter")
    ax.legend()
    return _save(fig, "fig4_quarters.png")


def grid(gx):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.scatter(gx.cv_auc, gx.test_auc, s=34, color=V.SERIES[0], edgecolor="white", linewidth=0.6)
    j = gx.cv_auc.idxmax()
    ax.scatter([gx.cv_auc[j]], [gx.test_auc[j]], s=120, facecolor="none", edgecolor=V.INK, linewidth=1.5, label="chosen on validation")
    ax.set_xlabel("mean validation AUC (expanding window)")
    ax.set_ylabel("test AUC")
    ax.set_title("XGBoost grid: validation against test")
    ax.legend(loc="lower right")
    return _save(fig, "fig5_grid.png")


def make_all(res, te, contrib, pit, gx):
    V.apply()
    X = te[pit].to_numpy(dtype=float)
    return {"deciles": deciles(res), "beeswarm": beeswarm(contrib, X, pit), "dependence": dependence(contrib, X, pit, res["prose"]["top_feature"]),
            "quarters": quarters(res), "grid": grid(gx)}
