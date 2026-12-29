"""Phase 28: window ranking, and a fixed holdout that cannot see its window."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import window_experiment as we


def errors():
    months = pd.date_range("2020-01-01", periods=4, freq="MS")
    return pd.DataFrame({"Naive": [2.0, 2, 2, 2], "XGBoost": [1.0, 1, 3, 3],
                         "SARIMA": [1.5, 1.5, 1.5, 1.5]}, index=months)


def test_every_contiguous_window_is_ranked():
    out = we.rank_windows(we.rolling_windows(errors(), 2))
    assert list(out.winner) == ["XGBoost", "SARIMA", "SARIMA"]
    assert out.margin_over_runner_up.iloc[0] == pytest.approx((1.5 - 1) / 1.5)
    assert out.margin_over_naive.iloc[0] == pytest.approx(0.5)


def test_ties_go_to_the_fixed_order_and_are_flagged():
    frame = errors().assign(SARIMA=[2.0, 2, 2, 2], XGBoost=[2.0, 2, 2, 2])
    out = we.rank_windows(we.rolling_windows(frame, 2))
    assert set(out.winner) == {"Naive"} and out.tied.all()
    assert (out.margin_over_runner_up == 0).all()


def test_summaries_count_wins_and_disagreement_with_the_reference():
    ranked = we.rank_windows(we.rolling_windows(errors(), 2))
    models, margins = we.summarize_windows(ranked, ["Naive", "XGBoost", "SARIMA"], {"full": "SARIMA"})
    wins = models.set_index("Model")
    assert wins.Wins.to_dict() == {"Naive": 0, "XGBoost": 1, "SARIMA": 2}
    assert wins.loc["XGBoost", "Wins_Lead_10pct"] == 1
    assert margins.iloc[0].Differs_From_full_Pct == pytest.approx(100 / 3)
    assert margins.iloc[0].Disjoint_Windows == 2


class Series:
    n = 40
    months = pd.date_range("2000-01-01", periods=n, freq="MS")
    otp = 90 + np.sin(np.arange(n))
    X = pd.DataFrame({"a": np.arange(n, dtype=float), "b": otp[::-1].copy()})


def flat_slow(history, months, steps):
    return np.full(steps, history.mean())


def run(otp, X, origin):
    return we.holdout_forecasts(otp, Series.months, X, origin,
                                sarima=flat_slow, prophet=flat_slow)


def test_nothing_from_inside_the_window_reaches_a_forecast():
    pytest.importorskip("xgboost")
    origin = 30
    otp, X = Series.otp.copy(), Series.X.copy()
    otp[origin:] = -1000
    X.iloc[origin:] = 1000
    clean, dirty = run(Series.otp, Series.X, origin), run(otp, X, origin)
    assert set(clean) == set(we.MODEL_ORDER)
    for model in clean:
        assert len(clean[model]) == 6
        np.testing.assert_array_equal(clean[model], dirty[model])


def test_baselines_are_frozen_at_the_cut():
    pytest.importorskip("xgboost")
    out = run(Series.otp, Series.X, 30)
    assert set(out["Naive"]) == {Series.otp[29]}
    assert out["3-Month MA"] == pytest.approx([Series.otp[27:30].mean()] * 6)


def test_xgboost_is_direct_and_one_step_matches_phase22():
    xgb = pytest.importorskip("xgboost")  # noqa: F841
    from scripts.rolling_origin_eval import xgboost_forecast
    origin = 30
    expected = xgboost_forecast(Series.X.iloc[:origin - 1], pd.Series(Series.otp[1:origin]),
                                Series.X.iloc[[origin - 1]])
    assert run(Series.otp, Series.X, origin)["XGBoost"][0] == expected


def test_committed_reports_follow_from_the_committed_forecasts():
    rolling = pd.read_csv(we.ROLLING_CSV, parse_dates=["target_month"])
    holdout = pd.read_csv(we.HOLDOUT_CSV, parse_dates=["target_month", "window_start"])
    assert holdout.window_start.nunique() == 119
    _, models, margins = we.build_reports(rolling, holdout)
    assert list(margins.Windows) == [122, 119, 113, 119]
    for built, path in [(models, we.MODELS_CSV), (margins, we.MARGINS_CSV)]:
        pd.testing.assert_frame_equal(built.reset_index(drop=True), pd.read_csv(path))
