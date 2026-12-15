"""Range filtering and the month-to-month change grid behind the Trends page."""
import numpy as np
import pandas as pd
import pytest

from shared import data


def test_mom_grid_values_and_shape(synthetic_df):
    grid = data.mom_change_grid(synthetic_df)
    assert list(grid.index) == [2025]
    assert list(grid.columns) == data.MONTH_ABBR
    assert np.isnan(grid.loc[2025, "Jan"])  # first month has no prior
    assert grid.loc[2025, "Feb"] == pytest.approx(2.0)
    assert grid.loc[2025, "Jun"] == pytest.approx(-2.0)
    assert grid.loc[2025, ["Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]].isna().all()


def test_mom_grid_missing_month_is_nan_not_two_month_change(synthetic_df):
    gappy = synthetic_df[synthetic_df["Month"] != "2025-03-01"]
    grid = data.mom_change_grid(gappy)
    assert np.isnan(grid.loc[2025, "Mar"])
    assert np.isnan(grid.loc[2025, "Apr"])  # Apr's prior (Mar) is missing
    assert grid.loc[2025, "May"] == pytest.approx(-1.0)


def test_since_cuts_to_years_before_latest():
    df = pd.DataFrame({"Month": pd.date_range("2020-01-01", "2025-12-01", freq="MS")})
    assert data.since(df, None) is df
    one = data.since(df, 1)
    assert one["Month"].min() == pd.Timestamp("2024-12-01") and len(one) == 13
    assert data.since(df, 3)["Month"].min() == pd.Timestamp("2022-12-01")

