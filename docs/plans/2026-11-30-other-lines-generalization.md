# Other-lines generalization: plan (not started)

**Goal:** test whether the paper's headline holds beyond one line and one metric. The headline is a statistical tie among SARIMA, Prophet and XGBoost, each about 30% better than the naive baselines, with zero-shot foundation models joining the tie (Phase 25). The README already lists "One line, one metric" as a limitation. This would turn it into a result.

**Status:** scoping only. Nothing here touches the frozen SIR data or any `phase22` to `phase25` file. Proposed by Ajay Sharma; needs Chinmay's agreement before it starts.

## Data available (MTA open data, data.ny.gov)

| Series | Dataset | Grain | Range | Series count |
|---|---|---|---|---|
| LIRR OTP | `6kq9-5ikh` | month x branch (+ AM/PM peak, off-peak) | 2015-01 to 2026-10 | ~12 branches |
| Subway terminal OTP | `f6rf-2a3t` | month x line x day type, with on-time and scheduled trips | 2015-01 to 2026-10 | 28 lines |
| Metro-North OTP | `83hw-i6xw` | month x line | 2020-01 to 2026-10 | ~5 lines |

About 142 months for LIRR and subway, and 82 for Metro-North. The SIR series has 239 months.

## Design decisions to agree on first

1. **Minimum training window.** The SIR protocol uses 120 months. That leaves about 22 origins for LIRR/subway and none for Metro-North. Proposal: use 60 months for the new series, which gives about 82 origins each (about 22 for Metro-North). Also re-run SIR at 60 months, so it is compared on the same footing.
2. **Freeze a vintage.** Pull all series once, record the retrieval date and commit the raw CSVs, the same way `fccm-griq` was frozen for SIR.
3. **Models.** Naive, 3- and 6-month MA, SARIMA(1,1,1)(1,1,1,12), Chronos-Bolt and Chronos-2 as in Phases 22 and 25. XGBoost on univariate lag and rolling features only, because the SIR features (delayed trains, scheduled trips) are not published for every system. Prophet is optional: it is the slowest model, and about 45 series x 82 origins is roughly 3,700 fits.
4. **Primary metric.** MAE per series, then each model's mean rank across series and a Friedman test. Pairwise Wilcoxon tests with a Holm correction against SARIMA.
5. **Subway day type.** Use weekday (`day_type = 1`) only, so each line contributes one series.

## Steps

1. `scripts/fetch_other_lines.py`: download and freeze the three datasets; tests on the parsing.
2. `scripts/other_lines_experiment.py`: reuse the forecasters in `rolling_origin_eval.py` and `foundation_model_experiment.py`; loop over series; save long-format predictions.
3. Reports: `phase26_other_lines_summary.csv` (MAE by model x series), `phase26_ranks.csv`, a figure of mean rank with confidence intervals.
4. Tests: one per new pure function, plus number checks in `test_report_numbers.py` style once numbers are final.
5. Write-up: one paragraph and one table for the paper's generalization section.

## Effort

About 2 to 3 evenings. Runtime is dominated by SARIMA (and Prophet, if included). Chronos covers all series in a few minutes on CPU.
