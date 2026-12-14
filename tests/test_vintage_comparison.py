"""Comparing results across data vintages.

The 2026-11 refresh regenerates every phase CSV. scripts/vintage_comparison.py
lines the archived 2026-06 values up against the live ones so that what moved
is read from a table rather than retyped by hand.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.vintage_comparison import (
    COMPARISON_CSV,
    NEW_ORIGINS_CSV,
    PHASE13_RANKINGS_CSV,
    compare_reports,
    new_origin_errors,
    phase13_rankings,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write(directory, name, frame):
    directory.mkdir(parents=True, exist_ok=True)
    frame.to_csv(directory / name, index=False)


class TestCompareReports:
    def test_lines_up_values_by_key_and_reports_the_change(self, tmp_path):
        old, new = tmp_path / "old", tmp_path / "new"
        _write(old, "r.csv", pd.DataFrame({"Model": ["A", "B"], "MAE": [1.0, 2.0]}))
        _write(new, "r.csv", pd.DataFrame({"Model": ["B", "A"], "MAE": [2.5, 0.75]}))
        out = compare_reports(old, new, [("Phase X", "r.csv", "Model", ["MAE"])])
        a = out[out["Key"] == "A"].iloc[0]
        assert (a["Phase"], a["Metric"]) == ("Phase X", "MAE")
        assert a["Value_2026_06"] == 1.0 and a["Value_2026_11"] == 0.75
        assert a["Change"] == pytest.approx(-0.25)

    def test_keeps_a_row_present_in_only_one_vintage(self, tmp_path):
        old, new = tmp_path / "old", tmp_path / "new"
        _write(old, "r.csv", pd.DataFrame({"Model": ["A"], "p_value": [0.04]}))
        _write(new, "r.csv", pd.DataFrame({"Model": ["A", "C"], "p_value": [0.06, 0.5]}))
        out = compare_reports(old, new, [("Phase X", "r.csv", "Model", ["p_value"])])
        c = out[out["Key"] == "C"].iloc[0]
        assert np.isnan(c["Value_2026_06"]) and c["Value_2026_11"] == 0.5


    def test_handles_a_key_column_named_metric(self, tmp_path):
        # phase14_timeseries_cv_summary.csv keys its rows by a column called "Metric".
        old, new = tmp_path / "old", tmp_path / "new"
        frame = pd.DataFrame({"Metric": ["MAE"], "Mean": [2.1]})
        _write(old, "r.csv", frame)
        _write(new, "r.csv", frame.assign(Mean=[2.0]))
        out = compare_reports(old, new, [("Phase 14", "r.csv", "Metric", ["Mean"])]).iloc[0]
        assert (out["Key"], out["Metric"]) == ("MAE", "Mean")
        assert out["Change"] == pytest.approx(-0.1)


class TestPhase13Rankings:
    def test_ranks_each_vintage_by_mae(self):
        tables = {
            "2026-01": pd.DataFrame({"Model": ["A", "B"], "MAE": [1.0, 2.0]}),
            "2026-11": pd.DataFrame({"Model": ["A", "B"], "MAE": [3.0, 2.0]}),
        }
        out = phase13_rankings(tables).set_index(["Vintage", "Model"])
        assert out.loc[("2026-01", "A"), "Rank"] == 1
        assert out.loc[("2026-11", "A"), "Rank"] == 2


class TestNewOriginErrors:
    def test_keeps_only_origins_after_the_old_vintage(self):
        preds = pd.DataFrame({
            "origin_index": [238, 239, 239],
            "target_month": ["2026-05-01", "2026-06-01", "2026-06-01"],
            "model": ["A", "A", "B"],
            "actual": [97.0, 98.8, 98.8],
            "predicted": [96.0, 97.3, 99.0],
        })
        out = new_origin_errors(preds, first_new_origin=239)
        assert len(out) == 2
        assert set(out["model"]) == {"A", "B"}
        assert out.set_index("model").loc["A", "abs_error"] == pytest.approx(1.5)


class TestCommittedOutputs:
    """The committed tables must agree with the files they were built from."""

    def test_comparison_matches_the_archive_and_the_live_csvs(self):
        out = pd.read_csv(REPO_ROOT / COMPARISON_CSV)
        row = out[(out["File"] == "phase22_rolling_origin_summary.csv")
                  & (out["Key"] == "SARIMA") & (out["Metric"] == "MAE")].iloc[0]
        archived = pd.read_csv(REPO_ROOT / "outputs/reports/vintages/2026-06/phase22_rolling_origin_summary.csv")
        live = pd.read_csv(REPO_ROOT / "outputs/reports/phase22_rolling_origin_summary.csv")
        assert row["Value_2026_06"] == pytest.approx(archived.set_index("Model").loc["SARIMA", "MAE"])
        assert row["Value_2026_11"] == pytest.approx(live.set_index("Model").loc["SARIMA", "MAE"])

    def test_new_origins_are_the_five_months_after_2026_05(self):
        out = pd.read_csv(REPO_ROOT / NEW_ORIGINS_CSV)
        assert sorted(out["target_month"].str[:7].unique()) == [
            "2026-06", "2026-07", "2026-08", "2026-09", "2026-10"]

    def test_phase13_rankings_cover_three_vintages(self):
        out = pd.read_csv(REPO_ROOT / PHASE13_RANKINGS_CSV)
        assert sorted(out["Vintage"].unique()) == ["2026-01", "2026-06", "2026-11"]
        xgb = out[out["Model"] == "XGBoost Fair"].set_index("Vintage")
        assert xgb.loc["2026-01", "MAE"] == pytest.approx(1.2087)
        assert xgb.loc["2026-06", "MAE"] == pytest.approx(1.6456)
