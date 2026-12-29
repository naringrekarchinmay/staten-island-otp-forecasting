"""Phase 27: intervals at an origin may use only that model's earlier errors."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import interval_experiment as ie


def predictions(errors, model="A"):
    months = pd.date_range("2020-01-01", periods=len(errors), freq="MS")
    return pd.DataFrame({"target_month": months, "model": model,
                         "actual": 90.0 + np.asarray(errors, float), "predicted": 90.0})


def test_bounds_come_from_earlier_errors_only():
    out = ie.intervals(predictions([0, 1, 2, 3, 4, 100]), warmup=4)
    first = out[(out.level == 80)].iloc[0]
    assert first.lower == pytest.approx(90 + np.percentile([0, 1, 2, 3], 10))
    assert first.upper == pytest.approx(90 + np.percentile([0, 1, 2, 3], 90))


def test_changing_the_present_and_future_leaves_earlier_bounds_alone():
    base = [0, 1, -1, 2, -2, 3, -3]
    a = ie.intervals(predictions(base), warmup=4)
    b = ie.intervals(predictions(base[:4] + [50, 60, 70]), warmup=4)
    for col in ["lower", "upper"]:
        assert a[a.level == 90].iloc[0][col] == b[b.level == 90].iloc[0][col]


def test_row_order_does_not_matter_and_models_do_not_mix():
    frame = pd.concat([predictions([1] * 6, "A"), predictions([5] * 6, "B")])
    out = ie.intervals(frame.sample(frac=1, random_state=1), warmup=4)
    assert set(out[out.model == "A"].upper) == {91.0}
    assert set(out[out.model == "B"].upper) == {95.0}


def test_summary_counts_only_scored_origins():
    out = ie.summarize_coverage(ie.intervals(predictions([0, 0, 0, 0, 0, 9]), warmup=4))
    row = out[out.Level == 80].iloc[0]
    assert (row.Origins, row.Coverage_Percentage) == (2, 50.0)
    assert row.Block_CI_Low <= 50 <= row.Block_CI_High


def test_wilson_interval_matches_a_hand_value():
    low, high = ie.wilson(80, 100)
    assert (round(low, 1), round(high, 1)) == (71.1, 86.7)


def test_committed_coverage_table_follows_from_the_phase22_forecasts():
    rows = pd.read_csv(ie.PREDICTIONS_CSV, parse_dates=["target_month"])
    pd.testing.assert_frame_equal(ie.summarize_coverage(ie.intervals(rows)),
                                  pd.read_csv(ie.COVERAGE_CSV))
