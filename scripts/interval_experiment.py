"""Phase 27: out-of-sample coverage of residual-quantile prediction intervals.

At each rolling origin the bounds come from that model's earlier one-step
errors only. The design was fixed before any result was computed, see
docs/plans/2026-12-29-interval-and-window-checks.md. This checks intervals on
the Phase 22 errors, not the dashboard's Phase 15 cross-validation bounds.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_CSV = ROOT / "outputs/predictions/phase22_rolling_origin_predictions.csv"
INTERVALS_CSV = ROOT / "outputs/predictions/phase27_intervals.csv"
COVERAGE_CSV = ROOT / "outputs/reports/phase27_interval_coverage.csv"

# Past 21 errors the 5th and 95th percentiles stop hugging the two extremes;
# 24 is the next whole number of years.
WARMUP = 24
LEVELS = {80: (10, 90), 90: (5, 95)}
BLOCK, RESAMPLES, SEED = 12, 10_000, 0


def intervals(predictions: pd.DataFrame, warmup: int = WARMUP) -> pd.DataFrame:
    """One row per model, level and scored origin."""
    rows = []
    for model, group in predictions.groupby("model", sort=False):
        group = group.sort_values("target_month")
        error = (group["actual"] - group["predicted"]).to_numpy()
        for i in range(warmup, len(group)):
            row = group.iloc[i]
            for level, percentiles in LEVELS.items():
                low, high = row["predicted"] + np.percentile(error[:i], percentiles)
                rows.append({"model": model, "level": level,
                             "target_month": row["target_month"],
                             "actual": row["actual"], "predicted": row["predicted"],
                             "lower": low, "upper": high,
                             "covered": bool(low <= row["actual"] <= high)})
    return pd.DataFrame(rows)


def wilson(hits: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson interval in percent. Assumes independent hits."""
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (centre - half), 100 * (centre + half)


def block_bootstrap(hits: np.ndarray, block: int = BLOCK) -> tuple[float, float]:
    """95% moving-block bootstrap interval in percent, keeping runs of misses."""
    n = len(hits)
    block = min(block, n)
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, n - block + 1, size=(RESAMPLES, -(-n // block)))
    index = (starts[..., None] + np.arange(block)).reshape(RESAMPLES, -1)[:, :n]
    low, high = np.percentile(100 * hits[index].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def summarize_coverage(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, level), group in table.groupby(["model", "level"], sort=False):
        hits = group.sort_values("target_month")["covered"].to_numpy(dtype=float)
        block_low, block_high = block_bootstrap(hits)
        wilson_low, wilson_high = wilson(int(hits.sum()), len(hits))
        rows.append({"Model": model, "Level": level, "Origins": len(hits),
                     "Coverage_Percentage": 100 * hits.mean(),
                     "Block_CI_Low": block_low, "Block_CI_High": block_high,
                     "Wilson_Low": wilson_low, "Wilson_High": wilson_high,
                     "Average_Width": (group["upper"] - group["lower"]).mean()})
    return pd.DataFrame(rows).sort_values(["Level", "Model"]).reset_index(drop=True)


def main() -> None:
    predictions = pd.read_csv(PREDICTIONS_CSV, parse_dates=["target_month"])
    table = intervals(predictions)
    table.to_csv(INTERVALS_CSV, index=False)
    summary = summarize_coverage(table)
    summary.to_csv(COVERAGE_CSV, index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
