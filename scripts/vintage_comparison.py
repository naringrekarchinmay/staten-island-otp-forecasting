"""Line up the 2026-06 and 2026-11 vintage results side by side.

The 2026-11 refresh regenerated every phase CSV. The 2026-06 results are
archived under outputs/reports/vintages/2026-06/. This script reads both and
writes three tables, so that what moved is read from data, not retyped:

- vintage_comparison_2026-06_vs_2026-11.csv: every headline value of Phases
  13 to 15 and 22 to 25 under each vintage, with the change.
- vintage_2026-11_new_origins.csv: each model's error on the five origins the
  refresh added (2026-06 to 2026-10). Five points are descriptive only.
- vintage_phase13_rankings.csv: the single six-month window's ranking under
  the 2026-01, 2026-06 and 2026-11 vintages.

Run from the repository root: python -m scripts.vintage_comparison
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = Path("outputs/reports")
ARCHIVE = REPORTS / "vintages"
COMPARISON_CSV = REPORTS / "vintage_comparison_2026-06_vs_2026-11.csv"
NEW_ORIGINS_CSV = REPORTS / "vintage_2026-11_new_origins.csv"
PHASE13_RANKINGS_CSV = REPORTS / "vintage_phase13_rankings.csv"

# First origin index the 2026-06 vintage did not have (it scored 120 to 238).
FIRST_NEW_ORIGIN = 239

# (phase, file, key column, metric columns)
SPECS = [
    ("Phase 13", "phase13_model_comparison.csv", "Model", ["MAE"]),
    ("Phase 14", "phase14_timeseries_cv_summary.csv", "Metric", ["Mean", "Standard_Deviation"]),
    ("Phase 15", "phase15_prediction_interval_summary.csv", "Interval",
     ["Lower_Residual_Bound", "Upper_Residual_Bound", "Coverage_Percentage", "Average_Interval_Width"]),
    ("Phase 22", "phase22_rolling_origin_summary.csv", "Model", ["MAE", "N"]),
    ("Phase 22", "phase22_rolling_origin_paired_vs_xgboost.csv", "Model", ["MeanAE_Diff", "p_value"]),
    ("Phase 23", "phase23_weather_comparison.csv", "Model", ["MAE", "MeanAE_Diff", "p_value"]),
    ("Phase 24", "phase24_autumn_comparison.csv", "Model", ["MAE", "MeanAE_Diff", "p_value"]),
    ("Phase 24", "phase24_autumn_by_regime.csv", "Regime", ["N", "Base_MAE", "Model_MAE", "Mean_Gain"]),
    ("Phase 25", "phase25_foundation_comparison.csv", "Model",
     ["MAE", "vs_XGBoost_Diff", "vs_XGBoost_p", "vs_SARIMA_Diff", "vs_SARIMA_p"]),
    ("Phase 25", "phase25_foundation_coverage.csv", "Model", ["Coverage_80", "Mean_Width"]),
]


def _long(path: Path, key: str, metrics: list[str]) -> pd.DataFrame:
    # Rename the key first: phase14's key column is itself called "Metric".
    frame = pd.read_csv(path)[[key, *metrics]].rename(columns={key: "Key"})
    return frame.melt(id_vars="Key", value_vars=metrics, var_name="Metric", value_name="Value")


def compare_reports(old_dir: Path, new_dir: Path, specs=SPECS) -> pd.DataFrame:
    """Every spec'd value under both vintages; a row missing from one side is kept as NaN."""
    parts = []
    for phase, name, key, metrics in specs:
        both = _long(old_dir / name, key, metrics).merge(
            _long(new_dir / name, key, metrics), on=["Key", "Metric"], how="outer",
            suffixes=("_2026_06", "_2026_11"))
        both.insert(0, "File", name)
        both.insert(0, "Phase", phase)
        parts.append(both)
    out = pd.concat(parts, ignore_index=True)
    out["Change"] = out["Value_2026_11"] - out["Value_2026_06"]
    return out


def phase13_rankings(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Rank the single-window models by MAE within each vintage (1 = best)."""
    rows = []
    for vintage, frame in tables.items():
        ranked = frame[["Model", "MAE"]].sort_values("MAE").reset_index(drop=True)
        ranked.insert(0, "Vintage", vintage)
        ranked["Rank"] = ranked.index + 1
        rows.append(ranked)
    return pd.concat(rows, ignore_index=True)


def new_origin_errors(predictions: pd.DataFrame, first_new_origin: int = FIRST_NEW_ORIGIN) -> pd.DataFrame:
    """Each model's absolute error on the origins the refresh added."""
    new = predictions[predictions["origin_index"] >= first_new_origin].copy()
    new["abs_error"] = (new["actual"] - new["predicted"]).abs()
    return (new[["target_month", "model", "actual", "predicted", "abs_error"]]
            .sort_values(["target_month", "model"]).reset_index(drop=True))


def main() -> None:
    comparison = compare_reports(ROOT / ARCHIVE / "2026-06", ROOT / REPORTS)
    comparison.to_csv(ROOT / COMPARISON_CSV, index=False)

    predictions = pd.concat([
        pd.read_csv(ROOT / "outputs/predictions/phase22_rolling_origin_predictions.csv"),
        pd.read_csv(ROOT / "outputs/predictions/phase25_foundation_predictions.csv"),
    ], ignore_index=True)
    new_origin_errors(predictions).to_csv(ROOT / NEW_ORIGINS_CSV, index=False)

    rankings = phase13_rankings({
        "2026-01": pd.read_csv(ROOT / ARCHIVE / "2026-01/phase13_model_comparison.csv"),
        "2026-06": pd.read_csv(ROOT / ARCHIVE / "2026-06/phase13_model_comparison.csv"),
        "2026-11": pd.read_csv(ROOT / REPORTS / "phase13_model_comparison.csv"),
    })
    rankings.to_csv(ROOT / PHASE13_RANKINGS_CSV, index=False)
    print(f"wrote {COMPARISON_CSV} ({len(comparison)} rows), {NEW_ORIGINS_CSV}, {PHASE13_RANKINGS_CSV}")


if __name__ == "__main__":
    main()
