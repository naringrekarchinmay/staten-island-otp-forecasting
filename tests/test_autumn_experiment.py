"""Leakage-free target-month calendar flag for the autumn experiment."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.autumn_experiment import target_calendar_flag


def test_november_target_flags_october_feature_rows():
    # A feature row for month t predicts t+1, so November target flags October rows.
    months = pd.to_datetime(["2020-10-01", "2020-11-01", "2020-12-01"])
    assert list(target_calendar_flag(months, [11])) == [1.0, 0.0, 0.0]


def test_autumn_target_flags_september_and_october_rows():
    months = pd.to_datetime(["2020-09-01", "2020-10-01", "2020-11-01"])
    assert list(target_calendar_flag(months, [10, 11])) == [1.0, 1.0, 0.0]


def test_flag_wraps_the_year_boundary():
    # December predicts January, which is neither November nor autumn.
    months = pd.to_datetime(["2020-12-01", "2021-01-01"])
    assert list(target_calendar_flag(months, [11])) == [0.0, 0.0]


def test_flag_is_binary_float():
    f = target_calendar_flag(pd.to_datetime(["2020-10-01", "2020-05-01"]), [11])
    assert f.dtype == float
    assert set(np.unique(f)) <= {0.0, 1.0}
