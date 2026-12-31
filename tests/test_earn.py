import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from earn import features as F
from earn import models as M

ROOT = Path(__file__).resolve().parents[1]


def test_window_before_open_and_after_close():
    dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    day = pd.Timestamp("2024-01-03")
    assert F.window_index(dates, day, "before_open") == (0, 1)     # close of Jan 2 to close of Jan 3
    assert F.window_index(dates, day, "after_close") == (1, 2)     # close of Jan 3 to close of Jan 4
    # a report on a non-trading day after the close reacts on the next session
    assert F.window_index(dates, pd.Timestamp("2024-01-06"), "after_close")[0] == 3


def test_history_features_use_only_the_past():
    e = pd.DataFrame({"ticker": ["A"] * 5, "actual_eps": [1.0, 1.1, 1.2, 1.3, 1.4],
                      "estimated_eps": [1.0, 1.0, 1.0, 1.0, 2.0], "Y_beat_estimate": [0, 1, 1, 1, 0]})
    f = F.history_features(e)
    assert np.isnan(f.loc[0, "surprise_lag1"])
    assert f.loc[1, "surprise_lag1"] == pytest.approx(0.0)
    assert f.loc[4, "surprise_lag1"] == pytest.approx(30.0)        # quarter 3's surprise, not quarter 4's
    assert f.loc[4, "beat_count_4"] == 3
    assert f.loc[4, "estimate_vs_last_actual"] == pytest.approx((2.0 - 1.3) / 1.3)


def test_utc_timestamps_are_placed_in_new_york_time():
    e = pd.DataFrame({"ticker": ["A", "B"], "earnings_date": ["2024-07-16 11:00:00", "2024-07-16 20:30:00"]})
    ts = pd.to_datetime(e["earnings_date"]).dt.tz_localize("UTC").dt.tz_convert("America/New_York")
    assert list(ts.dt.hour) == [7, 16]


def test_expanding_folds_never_look_ahead():
    tr = pd.DataFrame({"quarter": ["2021Q1"] * 3 + ["2021Q2"] * 3 + ["2021Q3"] * 3})
    for fit, val in M.folds(tr, 2):
        assert tr.quarter.iloc[fit].max() < tr.quarter.iloc[val].min()


@pytest.mark.skipif(not (ROOT / "reports" / "results.json").exists(), reason="run_all not run yet")
def test_documents_are_current():
    for tool in ("render.py", "make_notebook.py"):
        out = subprocess.run([sys.executable, str(ROOT / "tools" / tool), "--check"], capture_output=True, text=True)
        assert out.returncode == 0, out.stdout + out.stderr
