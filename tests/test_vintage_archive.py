"""The 2026-06 data vintage's results are archived and cannot drift.

The paper's fragility section compares the same single-window protocol across
data vintages (2026-01: XGBoost MAE 1.2087; 2026-06: 1.6456). Refreshing the
data regenerates every file under outputs/reports/, so the 2026-06 results
are copied to outputs/reports/vintages/2026-06/ before the refresh. These
tests pin the values the paper quotes, so a refresh that overwrote the
archive by mistake would fail here instead of silently changing the paper.
"""
import csv
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = REPO_ROOT / "outputs" / "reports" / "vintages" / "2026-06"

ARCHIVED_FILES = [
    "phase13_model_comparison.csv",
    "phase14_timeseries_cv_summary.csv",
    "phase15_prediction_interval_summary.csv",
    "phase22_rolling_origin_summary.csv",
    "phase22_rolling_origin_paired_vs_xgboost.csv",
    "phase22_rolling_origin_predictions.csv",
    "phase23_weather_comparison.csv",
    "phase24_autumn_comparison.csv",
    "phase24_autumn_by_regime.csv",
    "phase25_foundation_comparison.csv",
    "phase25_foundation_predictions.csv",
]


def rows(name):
    with open(ARCHIVE / name, newline="") as f:
        return list(csv.DictReader(f))


def mae(name, model, key="Model"):
    return float(next(r for r in rows(name) if r[key] == model)["MAE"])


def test_archive_states_its_vintage():
    text = (ARCHIVE / "README.txt").read_text(encoding="utf-8")
    assert "2006-01 to 2026-06" in text
    assert "2026-08-16" in text  # retrieval date of the frozen data


@pytest.mark.parametrize("name", ARCHIVED_FILES)
def test_archived_file_exists(name):
    assert (ARCHIVE / name).is_file(), f"{name} missing from the 2026-06 archive"


def test_phase13_single_window_value_the_paper_quotes():
    assert mae("phase13_model_comparison.csv", "XGBoost Fair") == pytest.approx(1.6456)


def test_phase22_is_the_119_origin_result():
    summary = rows("phase22_rolling_origin_summary.csv")
    assert {int(r["N"]) for r in summary} == {119}
    assert mae("phase22_rolling_origin_summary.csv", "XGBoost") == pytest.approx(1.5225, abs=5e-5)
    assert mae("phase22_rolling_origin_summary.csv", "SARIMA") == pytest.approx(1.3724, abs=5e-5)


def test_phase22_predictions_end_at_2026_05():
    months = {r["target_month"][:7] for r in rows("phase22_rolling_origin_predictions.csv")}
    assert len(months) == 119
    assert max(months) == "2026-05"


def test_phase25_chronos_result_on_the_frozen_vintage():
    assert mae("phase25_foundation_comparison.csv", "Chronos-2") == pytest.approx(1.2363, abs=5e-5)
    assert mae("phase25_foundation_comparison.csv", "Chronos-Bolt (small)") == pytest.approx(1.2391, abs=5e-5)
