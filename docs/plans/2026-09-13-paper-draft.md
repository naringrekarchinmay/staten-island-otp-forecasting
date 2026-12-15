# Paper Draft Rewrite Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking. One task per session unless the user says continue.

**Goal:** Replace the stale course report with a paper-shaped draft written against the frozen numbers, so the repository contains no artifact that still tells the retired "+18.7%" story. The draft is structured for a venue, not for a course, so that picking the paper back up later needs no second rewrite.

**Architecture:** The paper is a new document, `reports/paper.md`. The existing `reports/final_report.md` was a real submitted course deliverable, so it is archived rather than retroactively edited. Every number in the paper is asserted against a committed CSV by a pytest test written before the prose, which makes the existing "verify numbers mechanically" convention enforceable by CI instead of by discipline.

**Tech Stack:** Markdown, pytest, pandas, pandoc (for PDF), the frozen CSVs under `outputs/reports/`, figures under `outputs/figures/`.

## Global Constraints

- **The data stays frozen at 2006-01 to 2026-11** (Socrata `fccm-griq`, retrieved 2026-12-14; re-frozen by `2026-12-01-data-refresh-2026-11.md`, which replaced the 2026-06 vintage retrieved 2026-08-16). Do not refresh, do not rerun the experiment scripts in a way that rewrites the phase CSVs. `--report-only` is the only permitted rebuild. The 2026-06 results stay citable from `outputs/reports/vintages/2026-06/` and tag `vintage-2026-06`.
- **`is_autumn` is not adopted.** It is reported as Phase 24, a documented finding. The base model in every headline table is the Phase 22 XGBoost without it.
- **Every number in the paper must come from a committed CSV** and be asserted by `tests/test_report_numbers.py`. No hand-typed figures. If a number is not in a CSV, either it does not go in the paper or the CSV is the thing that needs fixing.
- **The operational / oracle distinction from Phase 23 must never be blurred.** See `docs/plans/2026-08-16-weather-features.md`.
- **The Phase 24 nuance must never be flattened.** The gain is regime isolation across the 103 non-autumn origins (99 on the 2026-06 vintage), not a model that predicts November. `phase24_autumn_by_regime.csv` shows autumn itself gets marginally worse.
- **Humanizer applies to all prose:** no em dashes, no AI vocabulary, no rule-of-three padding, straight quotes.
- **TDD:** the number-verification test is written and failing before the results prose is written.

## Assumption the user can override in one line

`reports/final_report.md` is moved to `reports/archive/` with its superseded banner intact, and `reports/paper.md` becomes the live document. The alternative is to overwrite `final_report.md` in place, which loses the record of what was actually submitted for the course.

---

## Phase A: Unblock the environment

### Task A1: Recreate the notebook venv and repoint the kernel

**Files:**
- Create: `.venv-notebooks/` (untracked)
- Modify: `.gitignore`

- [x] **Step 1:** Create the venv and install pinned deps

```bash
python3 -m venv .venv-notebooks
./.venv-notebooks/bin/pip install -r requirements-notebooks.txt
```

- [x] **Step 2:** Repoint the `conda-base-py` kernelspec at it

```bash
./.venv-notebooks/bin/python -m ipykernel install --user --name conda-base-py --display-name "Python (conda-base-py)"
```

- [x] **Step 3:** Confirm `.venv-notebooks/` is in `.gitignore`; add it if not.

### Task A2: Verify the environment reproduces the frozen results

- [x] **Step 1:** `/opt/anaconda3/bin/python3 -m pytest tests/` passes (91 tests at last commit).
- [x] **Step 2:** `./.venv-notebooks/bin/python -m scripts.autumn_experiment --report-only` runs clean and leaves `outputs/reports/phase24_*.csv` byte-identical (`git status` stays clean). Same for `python -m scripts.weather_experiment --report-only`.
- [x] **Step 3:** If any CSV changes, stop and report. A changed CSV means the frozen numbers are not reproducible and the paper cannot be written against them yet.

**Outcome (2026-09-13):** Both rebuilds ran clean. The Phase 24 CSVs came back byte-identical. The three Phase 23 CSVs came back differing at a maximum relative distance of 6.1e-13 across 51 numeric cells, which is floating-point summation order, not a moved result. Every value is identical at 4 decimal places and every p-value is identical at full precision. The rebuilt Phase 23 base MAE (1.5225064189494162) agrees with Phase 22 and Phase 24 exactly, where the committed file carried ...153, so the committed file was the odd one out. The working tree was restored to the committed artifacts rather than re-committing the churn. Figures also differ byte-wise on every rebuild because matplotlib stamps PNG metadata; that is not evidence a number moved.

**This constrains Task B1:** the number-verification test must compare at a stated rounding tolerance. An exact string or float equality test would be green today and red on someone else's machine for reasons that have nothing to do with the paper being wrong.

---

## Phase B: Make the numbers mechanically checkable (TDD, before any prose)

### Task B1: Number-verification test

**Files:**
- Create: `tests/test_report_numbers.py`

**Interfaces:**
- `extract_numbers(markdown_path: Path) -> dict[str, float]` pulling labelled values out of the paper's results tables.
- One test per results table, each asserting against the matching CSV with an explicit tolerance tied to the stated rounding.

- [x] **Step 1:** Write the failing tests first. `reports/paper.md` does not exist yet, so they fail on a missing file. That is the intended red state.
- [x] **Step 2:** Assert these bindings, reading each from its CSV rather than hardcoding:
  - Main comparison table to `phase22_rolling_origin_summary.csv` (MAE for SARIMA, Prophet, XGBoost, Naive, 3-Month MA, 6-Month MA; N = 124, was 119 on the 2026-06 vintage).
  - Paired p-values to `phase22_rolling_origin_paired_vs_xgboost.csv`.
  - Single-window table to `phase13_model_comparison.csv` (current vintage).
  - Cross-validation summary to `phase14_timeseries_cv_summary.csv` (2026-11 vintage: MAE 2.0816 +/- 0.5865; it was 2.1111 +/- 0.5621 on 2026-06, and the old report carried 2.11 +/- 0.5936).
  - Interval bounds, coverage, and widths to `phase15_prediction_interval_summary.csv` (2026-11 vintage: -2.6618/+3.5191, 80.0%, width 5.8714; -4.1132/+4.2441, 90.0%, width 7.7376. On 2026-06 they were -3.0296/+3.296, 79.4872%, width 6.1501; -3.873/+4.0214, 89.7436%, width 7.4622). The old report's -3.13/+3.36 and -4.48/+4.20 are wrong and are the reason this test exists.
  - Weather comparison to `phase23_weather_comparison.csv` and `phase23_weather_paired.csv`.
  - Autumn comparison to `phase24_autumn_comparison.csv` and the by-regime split to `phase24_autumn_by_regime.csv`.
  - SHAP ranking order to `shap_importance.csv`.
  - Data description counts to `data/raw/cleaned_staten_island_otp.csv`: 1,255 total rows, 251 in the 7-Day category, 2006-01 to 2026-11 (1,230 / 246 to 2026-06 before the refresh). The old report said 241.
- [x] **Step 3:** Also assert the same bindings against `README.md`, so the two documents cannot drift apart again.
- [x] **Step 4:** Watch every test fail for the right reason before moving on.

---

**Outcome (2026-09-13):** `tests/test_report_numbers.py` adds 14 tests. Tables opt in with an HTML comment naming their source CSV and mapping each column, so the binding is visible in the document itself rather than hidden in Python. Three tests check the checker against synthetic tables, including one that confirms 1.4 is accepted and 1.3 rejected as roundings of 1.3723, so the harness is known to be capable of failing.

Two numbers in README.md were wrong and are now fixed:

- **Cross-validated MAE spread.** README said `2.11 ± 0.59`. The CSV standard deviation is 0.5621, so it should read `2.11 ± 0.56`. The 0.59 was a survival of the pre-refresh 0.5936.
- **The November denominator.** README said November is the worst month "in 19 of 21 years". The series spans 21 calendar years but contains only 20 Novembers, because the data ends in June 2026. Verified independently from the raw data: 19 of 20, with 2007 the exception (September and November tied at 0.932, and the tie went to September). Now reads "19 of the 20 Novembers on record".

The three paper tests were confirmed failing against the absent file, then gated on `reports/paper.md` existing so that main keeps a green CI. The gate was verified by dropping in a stub paper with a deliberately wrong MAE: six tests fired, including the table mismatch and every missing prose fact. Once the file exists nothing can be skipped.

## Phase C: Write the paper

### Task C1: Scaffold, abstract, introduction

**Files:**
- Create: `reports/paper.md`

Target structure:

1. Abstract
2. Introduction
3. Related Work
4. Data
5. Methods
6. Results (subsections in Task C3)
7. Discussion
8. Limitations
9. Conclusion
10. References
11. Appendix: Reproducibility

- [ ] **Step 1:** Write the abstract. The claim, as README words it since the 2026-11 refresh: three models land within 0.14 MAE points of each other with 29% to 35% lower error than the naive forecast (XGBoost vs naive is borderline, p = 0.05), results are read as effect sizes because borderline tests moved across 0.05 between vintages, and a single-window hold-out on the same data produced confident rankings that reversed twice. No "+18.7%" anywhere.
- [ ] **Step 2:** Write the introduction. The contribution is the evaluation-protocol finding, not a new model. State that plainly rather than leading with XGBoost.
- [ ] **Step 3:** Adapt Related Work from the old report's Section 3. It is still accurate; add the forecasting-evaluation literature that motivates rolling origins and paired tests, since that is now the spine.

### Task C2: Data and Methods

- [ ] **Step 1:** Data section against the frozen vintage. State the retrieval date and that the Socrata source is updated in place and unversioned, so the date is the only identifier of the sample.
- [ ] **Step 2:** Methods: target definition, feature engineering (lags, rolling windows, calendar, operational), the five comparison models, and the recursive multi-step forecast.
- [ ] **Step 3:** Methods: the rolling-origin protocol as the primary design (124 origins, one-step-ahead, refit at each origin), the paired Wilcoxon test on errors matched by month, and the residual-percentile interval construction.
- [ ] **Step 4:** Methods: describe the single-window and expanding-window CV designs as secondary, and say up front why the single-window one is reported as a cautionary result.

### Task C3: Results

- [ ] **Step 1:** 6.1 Main comparison. The Phase 22 table plus the paired tests. State that the tests near 0.05 (SARIMA vs XGBoost p = 0.06, XGBoost vs naive p = 0.05, SARIMA vs Prophet p = 0.04) would not survive correction for multiple comparisons, and that the 2026-06 to 2026-11 refresh moved three of them across 0.05 in both directions while every MAE moved by less than 0.08 (`vintage_2026-11_notes.txt`).
- [ ] **Step 2:** 6.2 Fragility of single-window evaluation. Show the three vintages from `vintage_phase13_rankings.csv`: 2026-01 (XGBoost first, MAE 1.2087, 18.7% ahead of the best baseline), 2026-06 (XGBoost third of six, MAE 1.6456, behind Prophet and the 3-month moving average) and 2026-11 (XGBoost first again, 0.9837, Prophet last). Be explicit that two things changed together: five months of new data arrived and the six-month test window slid forward with it. The point is that the design is unstable under either, not that the vintage alone caused it.
- [ ] **Step 3:** 6.3 Interval calibration. Phase 15 numbers from the CSV, with the corrected bounds and widths. Coverage is in-sample by construction (notebook 09 scores on the same residuals that set the bounds), so it is not evidence of calibration; either run an out-of-sample check first or say so plainly.
- [ ] **Step 4:** 6.4 Feature attribution. SHAP ranking from `shap_importance.csv`, led by Month_Number and Delay_Rate.
- [ ] **Step 5:** 6.5 Weather does not help. Phase 23 as a plainly reported negative result, with the operational and oracle framings labelled separately in every sentence and table. Include the Feb 2026 and Mar 2018 cases: a 30 cm snow month with 94% OTP and a 59 cm snow month the base model forecast fine.
- [ ] **Step 6:** 6.6 The November effect and regime isolation. Phase 24. Lead with the by-regime split so the mechanism is visible before the headline MAE gain. State that `is_autumn` is documented but not adopted, and why.

### Task C4: Discussion, Limitations, Conclusion, References, Appendix

- [ ] **Step 1:** Discussion. What a planner can and cannot do with a one-step forecast whose 80% interval is about 6 OTP points wide.
- [ ] **Step 2:** Limitations. Update from the old Section 14: correct the sample size to 251, replace the era-dependence numbers, and remove "no exogenous drivers" as a limitation since weather was tested and reported as a null.
- [ ] **Step 3:** Conclusion. Retire the 18.7% claim explicitly.
- [ ] **Step 4:** References. Carry over Chen and Guestrin, Lundberg and Lee, Taylor and Letham, MTA Open Data. Add Open-Meteo / ERA5 for the weather data and a rolling-origin evaluation reference.
- [ ] **Step 5:** Reproducibility appendix: environment pins and why they are pinned, script invocations (`python -m scripts.*`), notebook order, and the CSV that backs each table.

### Task C5: Figures

- [ ] **Step 1:** Replace the old report's "figure placeholder" lines with real embedded images at `../outputs/figures/...`.
- [ ] **Step 2:** Include at minimum: `otp_trend.png`, `phase22_rolling_origin_errors.png`, `phase15_prediction_intervals.png`, `phase15_interval_coverage.png`, `shap_summary.png`, `phase23_weather_errors.png`, `phase24_autumn_errors.png`.
- [ ] **Step 3:** Verify every image path resolves from `reports/`.

### Task C6: Verification and prose pass

- [ ] **Step 1:** `pytest tests/test_report_numbers.py` goes green. Do not adjust the test to match the prose; adjust the prose.
- [ ] **Step 2:** Full suite green.
- [ ] **Step 3:** Humanizer pass over the whole paper.
- [ ] **Step 4:** Grep the repository for `18.7` and for `2026-01` and confirm every surviving hit is either in the archived report, in git history, or in a sentence that is explicitly describing the retired claim.

### Task C7: PDF and archival

- [ ] **Step 1:** Generate `reports/paper.pdf` with pandoc.
- [ ] **Step 2:** `git mv reports/final_report.md reports/archive/2026-07-final_report.md` and the same for `final_report.pdf`. Leave the superseded banner in place and add one line pointing at `reports/paper.md`.
- [ ] **Step 3:** Update any link to `reports/final_report.md` in README or docs.
- [ ] **Step 4:** Commit.

---

## Phase D: Loose ends

### Task D1: Fix the broken README image

- [x] `README.md` references `docs/images/phase22_rolling_origin_errors.png`, which does not exist. Either copy the figure from `outputs/figures/` into `docs/images/` or repoint the link. Then add a test that every relative image path in README and the paper resolves, so this cannot recur.

**Outcome (2026-12-14):** Repointed to `outputs/figures/phase22_rolling_origin_errors.png`, which the rolling-origin script regenerates, rather than copying it into `docs/images/` where a copy would go stale on the next refresh. `tests/test_doc_images.py` checks every local Markdown and `<img>` image in README and `reports/paper.md` (once it exists); it failed on the broken link first, then passed.

### Task D2: Fill in the GitHub repo About field

- [ ] `gh` is installed now, so this no longer needs a browser. Set description, website (the Streamlit URL), and topics with `gh repo edit`.

---

## Phase E: Parked, not in this plan

- `reports/final_presentation.pptx` (July) still carries the +18.7% story. It is a course artifact like the old report. Decide whether to archive it alongside or rebuild it from the paper. Not blocking.
- Adopting `is_autumn` into the base model and dashboard, post-paper.
- Daily storm-level weather as a new phase, given the monthly null.
- Refreshing the MTA data past 2026-11.
- Whether Phase 25 (Chronos zero-shot, beats XGBoost and ties SARIMA) goes in the paper. Needs Chinmay's call before Task C3.
