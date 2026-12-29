"""Phase 28: how much does the choice of evaluation window decide the winner?

(a) ranks the models on every contiguous window of the stored Phase 22
one-step forecasts. Those models were refitted monthly, so such a window is
not a single holdout.

(b) is the true fixed holdout: fit once before the window and forecast six
months with no actual from inside it. Unlike Phase 13 there are 119 windows,
not one, and no model (baselines and XGBoost features included) sees the
window. XGBoost is direct, one model per horizon on the unchanged Phase 22
features, so it never needs a future trip count.

Overlapping windows are not independent, so no p-values are computed. The
design is in docs/plans/2026-12-29-interval-and-window-checks.md.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.rolling_origin_eval import (
    DEFAULT_MIN_TRAIN,
    load_series,
    moving_average_forecast,
    naive_forecast,
    prophet_path,
    sarima_path,
    xgboost_forecast,
)

ROOT = Path(__file__).resolve().parents[1]
ROLLING_CSV = ROOT / "outputs/predictions/phase22_rolling_origin_predictions.csv"
HOLDOUT_CSV = ROOT / "outputs/predictions/phase28_holdout_predictions.csv"
WINNERS_CSV = ROOT / "outputs/reports/phase28_window_winners.csv"
MODELS_CSV = ROOT / "outputs/reports/phase28_window_model_summary.csv"
MARGINS_CSV = ROOT / "outputs/reports/phase28_window_margin_summary.csv"

MODEL_ORDER = ["Naive", "3-Month MA", "6-Month MA", "XGBoost", "SARIMA", "Prophet"]
HORIZON = 6
ROLLING = "a: rolling one-step"
HOLDOUT = "b: fixed holdout"


def holdout_forecasts(otp, months, X, origin, sarima=sarima_path, prophet=prophet_path):
    """Forecast months origin .. origin+5 from months before `origin` only."""
    history, hist_months = otp[:origin], months[:origin]
    last_row = X.iloc[[origin - 1]]
    return {
        "Naive": np.full(HORIZON, naive_forecast(history)),
        "3-Month MA": np.full(HORIZON, moving_average_forecast(history, 3)),
        "6-Month MA": np.full(HORIZON, moving_average_forecast(history, 6)),
        # Row t -> OTP at t+h, using only targets earlier than `origin`.
        "XGBoost": np.array([
            xgboost_forecast(X.iloc[:origin - h], pd.Series(otp[h:origin]), last_row)
            for h in range(1, HORIZON + 1)]),
        "SARIMA": sarima(history, hist_months, HORIZON),
        "Prophet": prophet(history, hist_months, HORIZON),
    }


def run_holdout() -> pd.DataFrame:
    df, feature_cols = load_series()
    otp = df["otp"].to_numpy()
    months = pd.DatetimeIndex(df["Month"])
    X = df[feature_cols].astype(float)
    origins = range(DEFAULT_MIN_TRAIN, len(df) - HORIZON + 1)
    rows = []
    for n, i in enumerate(origins, 1):
        for model, path in holdout_forecasts(otp, months, X, i).items():
            rows += [{"window_start": months[i], "target_month": months[i + h],
                      "horizon": h + 1, "model": model,
                      "actual": otp[i + h], "predicted": float(path[h])}
                     for h in range(HORIZON)]
        if n % 10 == 0 or n == len(origins):
            print(f"  {n}/{len(origins)} windows done", flush=True)
    return pd.DataFrame(rows)


def check_one_step(holdout: pd.DataFrame, rolling: pd.DataFrame) -> pd.Series:
    """Largest gap between horizon 1 here and the stored Phase 22 forecast."""
    merged = holdout[holdout.horizon == 1].merge(
        rolling, on=["target_month", "model"], suffixes=("", "_phase22"))
    gap = (merged.predicted - merged.predicted_phase22).abs()
    return gap.groupby(merged.model).max()


def rolling_windows(errors: pd.DataFrame, length: int) -> pd.DataFrame:
    """MAE per model over every contiguous window of a month-by-model error table."""
    means = errors.rolling(length).mean().iloc[length - 1:]
    means.insert(0, "window_months", length)
    means.insert(1, "window_start", errors.index[: len(means)])
    means.insert(2, "window_end", errors.index[length - 1:])
    return means.reset_index(drop=True)


def holdout_windows(holdout: pd.DataFrame) -> pd.DataFrame:
    ae = holdout.assign(ae=(holdout.actual - holdout.predicted).abs())
    table = ae.pivot_table(index="window_start", columns="model", values="ae").reset_index()
    table.columns.name = None
    table.insert(0, "window_months", HORIZON)
    ends = ae.groupby("window_start").target_month.max()
    table.insert(2, "window_end", ends.to_numpy())
    return table


def rank_windows(windows: pd.DataFrame) -> pd.DataFrame:
    """Add the winner and its margins: (other - winner) / other."""
    models = [m for m in MODEL_ORDER if m in windows.columns]
    # Rounding makes equal errors compare equal despite floating-point noise.
    values = windows[models].to_numpy().round(9)
    ordered = np.sort(values, axis=1)
    best, second = ordered[:, 0], ordered[:, 1]
    naive = values[:, models.index("Naive")]

    def margin(other):
        return np.divide(other - best, other, out=np.zeros_like(best), where=other > 0)

    return windows.assign(winner=np.array(models)[values.argmin(axis=1)],
                          tied=best == second,
                          margin_over_runner_up=margin(second),
                          margin_over_naive=margin(naive))


def summarize_windows(ranked: pd.DataFrame, models: list[str], references: dict[str, str]):
    """Per-model wins, and one row of margin and disagreement statistics."""
    n = len(ranked)
    length = int(ranked.window_months.iloc[0])
    big_lead = ranked.margin_over_runner_up >= 0.10

    per_model = []
    for model in models:
        won = ranked.winner == model
        row = {"Model": model, "Wins": int(won.sum()), "Win_Pct": 100 * won.mean(),
               "Wins_Lead_10pct": int((won & big_lead).sum()),
               "Wins_Lead_10pct_Pct": 100 * (won & big_lead).mean()}
        for name, reference in references.items():
            beats = (ranked[reference] - ranked[model]) >= 0.10 * ranked[reference]
            row[f"Beats_{name}_By_10pct_Pct"] = 100 * (beats & (ranked[reference] > 0)).mean()
        per_model.append(row)

    margins = {"Windows": n, "Disjoint_Windows": (n + length - 1) // length,
               "Tied_Windows": int(ranked.tied.sum())}
    for name, reference in references.items():
        margins[f"{name}_Reference"] = reference
        margins[f"Differs_From_{name}_Pct"] = 100 * (ranked.winner != reference).mean()
    for label, column in [("RunnerUp", "margin_over_runner_up"), ("Naive", "margin_over_naive")]:
        pct = 100 * ranked[column]
        for q, stat in [(0, "Min"), (.1, "P10"), (.25, "P25"), (.5, "Median"),
                        (.75, "P75"), (.9, "P90"), (1, "Max")]:
            margins[f"Margin_{label}_{stat}"] = pct.quantile(q)
        margins[f"Margin_{label}_10pct_Share"] = 100 * (ranked[column] >= 0.10).mean()
    return pd.DataFrame(per_model), pd.DataFrame([margins])


def full_sample_winner(predictions: pd.DataFrame) -> str:
    ae = (predictions.actual - predictions.predicted).abs()
    return ae.groupby(predictions.model).mean().idxmin()


def build_reports(rolling: pd.DataFrame, holdout: pd.DataFrame):
    """Window winners, per-model wins and margin statistics for both studies."""
    errors = rolling.assign(ae=(rolling.actual - rolling.predicted).abs()).pivot_table(
        index="target_month", columns="model", values="ae")[MODEL_ORDER]
    rolling_winner = full_sample_winner(rolling)
    studies = [(ROLLING, rank_windows(rolling_windows(errors, k)),
                {"Full_Sample": rolling_winner}) for k in (3, 6, 12)]
    studies.append((HOLDOUT, rank_windows(holdout_windows(holdout)),
                    {"Pooled_Holdout": full_sample_winner(holdout),
                     "Full_Sample": rolling_winner}))

    winners, models, margins = [], [], []
    for study, ranked, references in studies:
        length = ranked.window_months.iloc[0]
        per_model, row = summarize_windows(ranked, MODEL_ORDER, references)
        for table in (per_model, row):
            table.insert(0, "Study", study)
            table.insert(1, "Window_Months", length)
        winners.append(ranked.assign(study=study))
        models.append(per_model)
        margins.append(row)
    return pd.concat(winners), pd.concat(models), pd.concat(margins)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true",
                        help="rebuild reports from the saved holdout forecasts")
    args = parser.parse_args()
    dates = ["target_month"]
    rolling = pd.read_csv(ROLLING_CSV, parse_dates=dates)

    if args.report_only:
        holdout = pd.read_csv(HOLDOUT_CSV, parse_dates=dates + ["window_start"])
    else:
        holdout = run_holdout()
        holdout.to_csv(HOLDOUT_CSV, index=False)
    print("Largest horizon-1 gap from Phase 22:")
    print(check_one_step(holdout, rolling).to_string())

    winners, models, margins = build_reports(rolling, holdout)
    winners.to_csv(WINNERS_CSV, index=False)
    models.to_csv(MODELS_CSV, index=False)
    margins.to_csv(MARGINS_CSV, index=False)

    pooled = holdout.assign(ae=(holdout.actual - holdout.predicted).abs())
    print("\nPooled holdout MAE by model and horizon:")
    print(pooled.pivot_table(index="model", columns="horizon", values="ae").round(3).to_string())
    print(pooled.groupby("model").ae.mean().sort_values().round(4).to_string())
    print(models.round(1).to_string(index=False))
    print(margins.T.to_string())


if __name__ == "__main__":
    main()
