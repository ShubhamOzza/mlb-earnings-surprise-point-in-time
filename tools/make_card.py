"""Write reports/card.json, the portfolio card, from results.json. The thumbnail draws the test beat rate in each score
decile as bars, so the card carries no typed number.

    python tools/make_card.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

DESC = ("An earnings surprise model rebuilt after submission with point-in-time features. The original used today's "
        "company ratios for every past quarter and picked its model on the test set. Here XGBoost reaches a test AUC of "
        "{{results.xgb.test_auc:.4f}} on {{results.split.test.n:,}} reports, and the quarterly top 20 beat at "
        "{{results.strategy.top_hit:.0%}} against a {{results.split.test.base_rate:.0%}} base rate, yet their stock move "
        "around the report matches everyone else's. {{results.prose.n_hold}} of {{results.prose.n_claims}} registered claims hold.")


def thumb(res: dict) -> str:
    d = res["deciles"]
    parts = ['<svg viewBox="0 0 320 160" preserveAspectRatio="none">',
             '<text x="160" y="16" font-family="IBM Plex Mono,monospace" font-size="8.5" fill="rgba(20,30,20,.45)" '
             'text-anchor="middle">TEST BEAT RATE BY SCORE DECILE</text>',
             '<line x1="20" y1="140" x2="300" y2="140" stroke="#9aa5b1" stroke-width="0.8"/>']
    base = 140 - res["split"]["test"]["base_rate"] * 150
    for i, k in enumerate(sorted(d, key=int)):
        h = d[k]["hit"] * 150
        parts.append(f'<rect x="{30 + i * 27}" y="{140 - h:.1f}" width="21" height="{h:.1f}" rx="3" fill="#1F5C3E"/>')
    parts.append(f'<line x1="20" y1="{base:.1f}" x2="300" y2="{base:.1f}" stroke="#B5432F" stroke-width="1" stroke-dasharray="4 3"/>')
    return "".join(parts) + "</svg>"


if __name__ == "__main__":
    ctx = load_context(ROOT)
    card = {"tag": "Course project",
            "title": "Can a Model Tell Which Companies Will Beat Earnings Estimates?",
            "desc": render_text(DESC, ctx),
            "stack": ["Python", "XGBoost", "yfinance", "SHAP", "Equity research"],
            "page": "projects/mlb-earnings-surprise-point-in-time.html",
            "thumb": thumb(ctx["results"])}
    out = ROOT / "reports" / "card.json"
    out.write_text(json.dumps(card, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out.relative_to(ROOT))
