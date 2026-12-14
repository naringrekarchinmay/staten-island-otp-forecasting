"""Zero-shot time-series foundation models on the Phase 22 rolling-origin task.

Phase 22 found SARIMA, Prophet and XGBoost statistically tied, all about 30%
better than the naive baselines. This asks whether a pretrained foundation
model, used with no training or tuning on this series, can match them.

Chronos-Bolt and Chronos-2 (Amazon) forecast from the raw OTP history alone.
At each origin the model sees OTP up to and including month t and predicts
t+1, exactly as every Phase 22 model did. The Phase 22 predictions are read
from their frozen CSV, not re-run, so the comparison is against the published
numbers. This is a standalone experiment; no existing model or file changes.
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
    win_rate,
)

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "outputs/reports"
PREDICTION_DIR = ROOT / "outputs/predictions"
PHASE22_PREDICTIONS = PREDICTION_DIR / "phase22_rolling_origin_predictions.csv"
FIGURE = ROOT / "outputs/figures/phase25_foundation_errors.png"

# Hugging Face checkpoints; both run on CPU in under a minute for all origins.
FOUNDATION_MODELS = {
    "Chronos-Bolt (small)": "amazon/chronos-bolt-small",
    "Chronos-2": "amazon/chronos-2",
}
QUANTILES = [0.1, 0.5, 0.9]  # median is the point forecast; 0.1-0.9 is an 80% interval


def origin_contexts(otp: np.ndarray, origins) -> list[np.ndarray]:
    """History available at each origin: every value strictly before the target."""
    return [otp[:i].copy() for i in origins]


def forecast_quantiles(checkpoint: str, contexts: list[np.ndarray]) -> np.ndarray:
    """One-step quantile forecasts, shape (n_origins, len(QUANTILES))."""
    import torch
    from chronos import BaseChronosPipeline

    pipeline = BaseChronosPipeline.from_pretrained(checkpoint, device_map="cpu",
                                                   torch_dtype=torch.float32)
    torch.manual_seed(0)
    q, _ = pipeline.predict_quantiles(
        [torch.tensor(c, dtype=torch.float32) for c in contexts],
        prediction_length=1, quantile_levels=QUANTILES)
    # Chronos-2 returns a list of (variates, horizon, quantiles); Bolt a tensor
    # of (batch, horizon, quantiles). Normalise both to (batch, quantiles).
    if isinstance(q, list):
        q = torch.stack([x.reshape(-1, len(QUANTILES))[-1] for x in q])
    return np.asarray(q, dtype=float).reshape(len(contexts), len(QUANTILES))


def run(min_train: int = DEFAULT_MIN_TRAIN) -> pd.DataFrame:
    df, _ = load_series()
    otp, months = df["otp"].to_numpy(), pd.DatetimeIndex(df["Month"])
    origins = list(rolling_origins(len(df), min_train))
    contexts = origin_contexts(otp, origins)
    print(f"{len(df)} months; {len(origins)} origins")

    records = []
    for name, checkpoint in FOUNDATION_MODELS.items():
        q = forecast_quantiles(checkpoint, contexts)
        for row, i in zip(q, origins):
            records.append({"origin_index": i, "target_month": months[i], "model": name,
                            "actual": otp[i], "predicted": row[1],
                            "lower_80": row[0], "upper_80": row[2]})
        print(f"  {name}: done")
    return pd.DataFrame(records)


def interval_coverage(predictions: pd.DataFrame) -> pd.DataFrame:
    """Share of actuals inside each model's 80% interval, and its mean width."""
    p = predictions.dropna(subset=["lower_80", "upper_80"])
    inside = (p["actual"] >= p["lower_80"]) & (p["actual"] <= p["upper_80"])
    return (p.assign(inside=inside, width=p["upper_80"] - p["lower_80"])
             .groupby("model").agg(Coverage_80=("inside", "mean"), Mean_Width=("width", "mean"))
             .reset_index().rename(columns={"model": "Model"}))


def combine(foundation: pd.DataFrame) -> pd.DataFrame:
    """Frozen Phase 22 predictions plus the foundation-model rows."""
    phase22 = pd.read_csv(PHASE22_PREDICTIONS, parse_dates=["target_month"])
    both = pd.concat([phase22, foundation], ignore_index=True)
    months_per_model = both.groupby("model")["target_month"].nunique()
    assert months_per_model.nunique() == 1, f"models scored on different origins: {months_per_model}"
    return both


def plot_results(predictions: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    wide = (predictions.assign(ae=(predictions["actual"] - predictions["predicted"]).abs())
            .pivot_table(index="target_month", columns="model", values="ae"))
    order = wide.mean().sort_values().index
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 9))
    for m in order:
        wide[m].rolling(12, min_periods=6).mean().plot(
            ax=top, linewidth=2 if m in FOUNDATION_MODELS else 1.1, label=m)
    top.set_title("Rolling 12-month MAE: zero-shot foundation models vs Phase 22 models")
    top.set_ylabel("MAE (OTP points)"); top.set_xlabel(""); top.legend(ncol=3, fontsize=9); top.grid(alpha=0.3)
    bottom.boxplot([wide[m].dropna() for m in order], tick_labels=list(order), showfliers=True)
    bottom.set_title("Absolute-error distribution across origins")
    bottom.set_ylabel("Absolute error (OTP points)"); bottom.grid(alpha=0.3, axis="y")
    bottom.tick_params(axis="x", labelrotation=15)
    fig.tight_layout(); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-train", type=int, default=DEFAULT_MIN_TRAIN)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    preds_path = PREDICTION_DIR / "phase25_foundation_predictions.csv"
    if args.report_only:
        foundation = pd.read_csv(preds_path, parse_dates=["target_month"])
    else:
        foundation = run(min_train=args.min_train)
        foundation.to_csv(preds_path, index=False)

    predictions = combine(foundation)
    summary = (summarize(predictions)
               .merge(win_rate(predictions), on="Model", how="left")
               .merge(paired_comparison(predictions, "XGBoost")[["Model", "MeanAE_Diff", "p_value"]]
                      .rename(columns={"MeanAE_Diff": "vs_XGBoost_Diff", "p_value": "vs_XGBoost_p"}),
                      on="Model", how="left")
               .merge(paired_comparison(predictions, "SARIMA")[["Model", "MeanAE_Diff", "p_value"]]
                      .rename(columns={"MeanAE_Diff": "vs_SARIMA_Diff", "p_value": "vs_SARIMA_p"}),
                      on="Model", how="left"))
    summary.to_csv(REPORT_DIR / "phase25_foundation_comparison.csv", index=False)
    coverage = interval_coverage(foundation)
    coverage.to_csv(REPORT_DIR / "phase25_foundation_coverage.csv", index=False)
    plot_results(predictions, FIGURE)

    print(f"\n=== Rolling-origin comparison ({predictions['target_month'].nunique()} one-step forecasts) ===")
    print(summary.to_string(index=False))
    print("\n=== Foundation-model 80% intervals ===")
    print(coverage.to_string(index=False))


if __name__ == "__main__":
    main()
