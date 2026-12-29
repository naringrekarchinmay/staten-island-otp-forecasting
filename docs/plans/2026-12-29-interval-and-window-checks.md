# Out-of-sample interval check (Phase 27) and holdout-window study (Phase 28)

Every choice below was written and committed before any result was computed.
Data stays frozen at the 2026-11 vintage. No existing output, data file or
model is rewritten. `is_autumn` is not adopted.

Inputs: the 124 stored one-step forecasts per model (target months 2016-07 to
2026-10) in `outputs/predictions/phase22_rolling_origin_predictions.csv`.

## Phase 27: intervals from earlier errors only

- Error: actual minus predicted, per model.
- At each origin the bounds are the forecast plus the 10th and 90th (80%) or
  5th and 95th (90%) percentiles of that model's errors at all earlier origins.
  Linear interpolation (`np.percentile` default), as in notebook 09. No
  clipping at 100. Bounds count as covered.
- Warm-up: 24 origins. With fewer than 21 errors the 5th and 95th linear
  percentiles sit between the two most extreme values only, and 24 is the next
  whole number of years, so each calendar month has been seen twice. 100
  origins are scored.
- Coverage uncertainty: 95% moving-block bootstrap of the hit sequence (block
  12 months, 10,000 resamples, seed 0), because misses cluster in time. A
  Wilson interval is listed beside it; it assumes independence and is only
  approximate.
- Whatever comes out is reported. No second method is tried.

This tests residual-quantile intervals on rolling-origin errors. It does not
test the dashboard's Phase 15 bounds, which come from 5-fold CV residuals.

## Phase 28: holdout-window study (E1)

Margins: (other MAE minus winner MAE) / other MAE, the same convention as the
retired 18.7% figure. "Other" is the runner-up, or the naive forecast (margin
0 when naive wins). Exact ties go to the first of Naive, 3-Month MA, 6-Month
MA, XGBoost, SARIMA, Prophet, and are counted. Overlapping windows are not
independent, so no p-values are computed.

(a) Every contiguous 3, 6 and 12-month window of the stored one-step
forecasts (122, 119 and 113 windows). Models were refitted monthly, so a
window here is not a single holdout. Reference winner: lowest MAE over all
124 months.

(b) Fixed holdout: at each of the 119 origins with six months ahead, fit once
on months before the window and forecast all six.

- Naive and moving averages: computed at the cut and held flat.
- SARIMA and Prophet: same specification as Phase 22, six steps.
- XGBoost: direct, one model per horizon h = 1 to 6. It maps the feature row
  of month t to OTP at t+h, trains only on pairs whose target precedes the
  window, and predicts from the last row before the window. Feature columns
  are unchanged, so h = 1 is exactly the Phase 22 model. No recursion, so no
  future trip counts are ever needed.
- Reference winners: the pooled winner of (b) and the Phase 22 winner.
- Differs from Phase 13: 119 windows, not one; no actual from inside a window
  reaches any model (Phase 13 advanced the naive and moving averages on true
  history and gave XGBoost each test month's real features); the series is
  the feature table (2006-07 to 2026-10), not the raw one through 2026-11.

## Tasks

- [ ] Tests for both studies, watched failing
- [ ] `scripts/interval_experiment.py` and `scripts/window_experiment.py`
- [ ] Run, commit result files
- [ ] Update the papers folder
