"""Foundation-model experiment: leakage-free contexts, coverage, and the frozen results.

Chronos itself is not installed in CI, so these tests cover the logic around
it and the committed Phase 25 outputs, not the model call.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.foundation_model_experiment import (
    FOUNDATION_MODELS,
    PHASE22_PREDICTIONS,
    PREDICTION_DIR,
    interval_coverage,
    origin_contexts,
)
from scripts.rolling_origin_eval import rolling_origins


def test_context_ends_just_before_the_target():
    otp = np.arange(10, dtype=float)
    origins = list(rolling_origins(n_obs=10, min_train=6))
    for i, ctx in zip(origins, origin_contexts(otp, origins)):
        assert len(ctx) == i
        assert ctx[-1] == otp[i - 1]  # last value seen is month t, target is t+1


def test_contexts_are_copies_not_views():
    otp = np.arange(8, dtype=float)
    ctx = origin_contexts(otp, [5])[0]
    ctx[0] = -1.0
    assert otp[0] == 0.0


def test_interval_coverage_counts_bounds_as_inside():
    preds = pd.DataFrame({"model": ["A"] * 3, "actual": [1.0, 2.0, 5.0],
                          "lower_80": [1.0, 0.0, 0.0], "upper_80": [2.0, 2.0, 4.0]})
    row = interval_coverage(preds).iloc[0]
    assert row["Coverage_80"] == pytest.approx(2 / 3)
    assert row["Mean_Width"] == pytest.approx(7 / 3)


def test_committed_predictions_cover_the_phase22_origins():
    phase22 = pd.read_csv(PHASE22_PREDICTIONS, parse_dates=["target_month"])
    phase25 = pd.read_csv(PREDICTION_DIR / "phase25_foundation_predictions.csv",
                          parse_dates=["target_month"])
    assert set(phase25["model"]) == set(FOUNDATION_MODELS)
    months22 = set(phase22["target_month"])
    for _, group in phase25.groupby("model"):
        assert set(group["target_month"]) == months22
        # Actuals must be the same series Phase 22 scored.
        merged = group.merge(phase22[phase22["model"] == "XGBoost"],
                             on="target_month", suffixes=("", "_22"))
        assert np.allclose(merged["actual"], merged["actual_22"])
