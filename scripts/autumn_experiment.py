"""Test whether an explicit autumn calendar flag improves the OTP forecast.

Follow-up to the weather negative result (Phase 23). The Staten Island Railway's
worst month is reliably November (mean OTP 87.8% against 96.2% for the rest of
the year, the worst month in 19 of 21 years, no time trend), the classic autumn
slippery-rail season. Month_Number is already the base model's top feature, so
this asks whether making the autumn regime explicit adds anything beyond it.

The flag is leakage-free: it depends only on the calendar of the target month,
which is always known when the forecast is made. The comparison reuses the
Phase 22 rolling-origin harness, so the base XGBoost is byte-for-byte the Phase
22 model and the flag is the only difference. The base model is NOT modified;
this is a standalone experiment.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.rolling_origin_eval import (
    DEFAULT_MIN_TRAIN,
    load_series,
    paired_comparison,
    rolling_origins,
    summarize,
    xgboost_forecast,
)

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "outputs/reports"
PREDICTION_DIR = ROOT / "outputs/predictions"
FIGURE = ROOT / "outputs/figures/phase24_autumn_errors.png"

AUTUMN_TARGET_MONTHS = [10, 11]  # October and November targets


def target_calendar_flag(feature_months, target_month_numbers) -> np.ndarray:
    """1.0 where the month AFTER each feature month falls in the given months.

    A feature row for month t predicts t+1, so a November target (11) flags the
    October feature rows. Depends only on the calendar, so it carries no OTP
    information and is known at forecast time.
    """
    nxt = (pd.DatetimeIndex(feature_months) + pd.DateOffset(months=1)).month
    return np.isin(nxt, target_month_numbers).astype(float)


def november_effect() -> pd.DataFrame:
    """Per-calendar-month OTP summary that quantifies the autumn slump."""
    clean = pd.read_csv(ROOT / "data/raw/cleaned_staten_island_otp.csv", parse_dates=["Month"])
    d7 = clean[clean["Day Time"] == "7-Day"].copy()
    d7["otp"] = d7["On-Time Performance"] * 100
    d7["mon"] = d7["Month"].dt.month
    g = d7.groupby("mon")["otp"].agg(Mean_OTP="mean", Min_OTP="min",
                                     Std_OTP="std", N="count").reset_index()
    g = g.rename(columns={"mon": "Month_Number"})
    # How often each calendar month is the worst month of its year.
    worst = d7.loc[d7.groupby(d7["Month"].dt.year)["otp"].idxmin(), "Month"].dt.month
    g["years_worst"] = g["Month_Number"].map(worst.value_counts()).fillna(0).astype(int)
    return g


def build_variants():
    """Base and autumn-flagged feature matrices over the 7-Day series."""
    df, feature_cols = load_series()
    months = pd.DatetimeIndex(df["Month"])
    base = df[feature_cols].astype(float)
    nov = base.copy(); nov["target_is_november"] = target_calendar_flag(months, [11])
    aut = base.copy(); aut["target_is_autumn"] = target_calendar_flag(months, AUTUMN_TARGET_MONTHS)
    return df, {"XGBoost": base,
                "XGBoost + is_november": nov,
                "XGBoost + is_autumn": aut}


def run(min_train: int = DEFAULT_MIN_TRAIN) -> pd.DataFrame:
    df, variants = build_variants()
    months = pd.DatetimeIndex(df["Month"]); otp = df["otp"].to_numpy()
    origins = list(rolling_origins(len(df), min_train))
    print(f"{len(df)} months; {len(origins)} origins")
    records = []
    for n, i in enumerate(origins, 1):
        y_train = pd.Series(otp[1:i]); tgt = months[i]
        for name, X in variants.items():
            pred = xgboost_forecast(X.iloc[: i - 1], y_train, X.iloc[[i - 1]])
            records.append({"target_month": tgt, "model": name,
                            "actual": otp[i], "predicted": pred})
        if n % 40 == 0 or n == len(origins):
            print(f"  {n}/{len(origins)}")
    return pd.DataFrame(records)


def regime_breakdown(predictions: pd.DataFrame, model: str,
                     reference: str = "XGBoost") -> pd.DataFrame:
    """Where the model's error reduction over the reference comes from."""
    wide = (predictions.assign(ae=(predictions["actual"] - predictions["predicted"]).abs())
            .pivot_table(index="target_month", columns="model", values="ae"))
    tmon = pd.DatetimeIndex(wide.index).month
    rows = []
    for label, mask in [("autumn (Oct/Nov)", np.isin(tmon, AUTUMN_TARGET_MONTHS)),
                        ("rest of year", ~np.isin(tmon, AUTUMN_TARGET_MONTHS))]:
        sub = wide[mask]
        rows.append({"Regime": label, "N": int(len(sub)),
                     "Base_MAE": sub[reference].mean(),
                     "Model_MAE": sub[model].mean(),
                     "Mean_Gain": (sub[reference] - sub[model]).mean()})
    return pd.DataFrame(rows)


def plot_results(predictions: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    wide = (predictions.assign(ae=(predictions["actual"] - predictions["predicted"]).abs())
            .pivot_table(index="target_month", columns="model", values="ae"))
    order = ["XGBoost", "XGBoost + is_november", "XGBoost + is_autumn"]
    order = [m for m in order if m in wide.columns]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 9))
    for m in order:
        wide[m].rolling(12, min_periods=6).mean().plot(ax=top, linewidth=1.8, label=m)
    top.set_title("Rolling 12-month MAE: base vs explicit autumn flag")
    top.set_ylabel("MAE (OTP points)"); top.set_xlabel(""); top.legend(fontsize=9); top.grid(alpha=0.3)
    bottom.boxplot([wide[m].dropna() for m in order],
                   tick_labels=[m.replace("XGBoost + ", "").replace("XGBoost", "base") for m in order],
                   showfliers=True)
    bottom.set_title("Absolute-error distribution across origins")
    bottom.set_ylabel("Absolute error (OTP points)"); bottom.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-train", type=int, default=DEFAULT_MIN_TRAIN)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    preds_path = PREDICTION_DIR / "phase24_autumn_predictions.csv"
    if args.report_only:
        predictions = pd.read_csv(preds_path, parse_dates=["target_month"])
    else:
        predictions = run(min_train=args.min_train)
        predictions.to_csv(preds_path, index=False)

    summary = summarize(predictions).merge(
        paired_comparison(predictions, reference="XGBoost")[["Model", "MeanAE_Diff", "p_value"]],
        on="Model", how="left")
    summary.to_csv(REPORT_DIR / "phase24_autumn_comparison.csv", index=False)
    breakdown = regime_breakdown(predictions, "XGBoost + is_autumn")
    breakdown.to_csv(REPORT_DIR / "phase24_autumn_by_regime.csv", index=False)
    november_effect().to_csv(REPORT_DIR / "phase24_november_effect.csv", index=False)
    plot_results(predictions, FIGURE)

    print(f"\n=== Overall ({predictions['target_month'].nunique()} origins) ===")
    print(summary.to_string(index=False))
    print("\n=== Where the is_autumn gain comes from ===")
    print(breakdown.to_string(index=False))


if __name__ == "__main__":
    main()
