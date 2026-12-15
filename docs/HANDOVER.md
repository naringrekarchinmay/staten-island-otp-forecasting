# Session Handover

**Written 2026-12-14, after the 2026-11 data refresh and the MTA-theme
dashboard work. Read this first in a new session.** CI green (145 passed,
3 skipped locally).

## The project in one paragraph

Forecasting next-month Staten Island Railway on-time performance (7-Day OTP,
without boat) from 20 years of MTA open data. Live Streamlit dashboard at
https://staten-island-otp-forecasting.streamlit.app, repo
`naringrekarchinmay/staten-island-otp-forecasting`, pytest + GitHub Actions
CI. The user (Chinmay, works in transit analytics) is writing a **paper** with
Dr. Vaida; the target was August 2026, so it is overdue. Writing the paper
(`docs/plans/2026-09-13-paper-draft.md`, Phase C) is the priority.

## The data vintage (frozen for the paper)

Data frozen at vintage **2006-01 to 2026-11** (Socrata `fccm-griq`, retrieved
**2026-12-14**): 1,255 rows, 251 months in the 7-Day series, 244 feature rows,
124 rolling origins. Re-frozen on 2026-12-14 by
`docs/plans/2026-12-01-data-refresh-2026-11.md`. **Do not refresh the MTA data
again** until the paper is submitted; a refresh moves every number in the
prose. If new months land, footnote them.

Earlier vintages are kept so the paper can cite them:
- **2026-06** (retrieved 2026-08-16): git tag `vintage-2026-06`, result files
  in `outputs/reports/vintages/2026-06/`, guarded by
  `tests/test_vintage_archive.py`.
- **2026-01**: the Phase 13 single-window result only, in
  `outputs/reports/vintages/2026-01/` (recovered from git `f8946bf^`).
- What held and what moved between 2026-06 and 2026-11:
  `outputs/reports/vintage_2026-11_notes.txt`, built by
  `python -m scripts.vintage_comparison`.

## The honest headline

Rolling-origin evaluation, 124 one-step-ahead forecasts, paired Wilcoxon
(`outputs/reports/phase22_*`):

| Model | MAE | vs XGBoost |
|---|--:|---|
| SARIMA | 1.368 | tie, p=0.06 |
| Prophet | 1.496 | tie, p=0.91 |
| XGBoost | 1.506 | reference |
| Naive | 2.117 | XGBoost 29% lower, borderline (p=0.05) |
| 3-mo MA / 6-mo MA | 2.19 / 2.25 | XGBoost better, p<=0.007 |

**Claim, as worded in README (approved by Chinmay 2026-12-14):** the top three
land within 0.14 points of each other and have 29% to 35% lower error than the
naive forecast. Read results as effect sizes, not pass/fail at 0.05: the five
new months moved three borderline tests across 0.05 in both directions
(XGBoost vs Naive 0.033 -> 0.050, SARIMA vs Prophet 0.085 -> 0.042,
`is_november` 0.038 -> 0.052) while every Phase 22 MAE moved by less than 0.08.
October 2026 caused most of it: the models predicted the usual autumn dip and
actual OTP was 98.6.

**The fragility result now has three vintages.** The single six-month
hold-out (Phase 13) ranked XGBoost 1st, 3rd, 1st on the 2026-01, 2026-06 and
2026-11 vintages, and Prophet 4th, 1st, 6th. The old "XGBoost beats baselines
by 18.7%" claim is retired. This is the paper's methods contribution.

Intervals (Phase 15): 80.0% / 90.0% coverage at 80/90%, but **in-sample by
construction**. Notebook 09 scores coverage on the same CV residuals that set
the bounds, so it cannot show calibration. README says so; an out-of-sample
check is still to do.

## Findings beyond the headline (all on 124 origins)

1. **Weather does NOT help (Phase 23, negative).** Monthly snow/precip/temp
   added to XGBoost: oracle +0.073 worse (p=0.81), operational +0.207 worse
   (p=0.51). Operational vs oracle framing must never be blurred (see
   `docs/plans/2026-08-16-weather-features.md`). Open-Meteo revised its
   weather history between pulls, so Phase 23's changes mix the new months
   with revised inputs.
2. **The real seasonal driver is November (Phase 24).** Mean OTP 88.1% vs
   96.3% for the rest of the year, worst month in 20 of the 21 Novembers on
   record, no trend (autumn slippery-rail season, plus Sandy 2012). A
   leakage-free `is_autumn` flag (target month Oct/Nov) improves the forecast:
   **1.506 -> 1.383, -8.1%, p=0.013.** CRUCIAL NUANCE: the gain comes from the
   103 non-autumn origins (+0.153); the 21 autumn origins get slightly worse
   (-0.029). It is regime isolation, not autumn prediction.
3. **Chronos zero-shot (Phase 25, from PR #1).** Chronos-2 1.231 and
   Chronos-Bolt 1.244 beat XGBoost (p=0.002, 0.004) and tie SARIMA (p=0.06,
   0.28). 80% coverage 75.8% / 77.4% (out-of-sample, unlike Phase 15).
   Whether the paper covers it is undecided.
4. **Feb 2026 snowstorm** (OTP 94%, 30 cm snow) is a real disruption but is not
   predictable from monthly weather even in hindsight.

## Parked decision (recommendation: do NOT adopt)

`is_autumn` is documented but **not** adopted into the base model. Adopting it
would re-open every frozen number mid-paper for no change in conclusion
(1.38 vs SARIMA 1.37 is still a tie). Revisit after submission.

## Immediate next steps, in order

1. **Write the paper**: `docs/plans/2026-09-13-paper-draft.md`, Phase C
   (Tasks C1 to C7). `reports/paper.md` does not exist yet; the number tests in
   `tests/test_report_numbers.py` switch on when it does.
2. **Decide two things for the paper with Chinmay:** whether Phase 25
   (Chronos) goes in, and whether to run an out-of-sample interval check
   before quoting Phase 15.
3. **Send Dr. Vaida a short update.** The story changed: three-way tie, weather
   null, autumn regime isolation, a third vintage confirming the fragility, and
   Chronos. Show Chinmay the draft first.
4. Paper plan Phase D loose ends: README links
   `docs/images/phase22_rolling_origin_errors.png`, which does not exist
   (Task D1); GitHub repo **About** field is empty (Task D2, `gh repo edit`).
5. Later, optional: adopt `is_autumn` post-submission; daily storm-level
   weather as a new phase.

## Environment

Two environments, both conda-based because the pip wheel for scipy 1.15.3
fails to load on macOS 27 (`_spropack ... zero-fill section type`):

```bash
cd "/Users/chinmaynaringrekar/Projects/Staten Island OTP forcasting"
# Notebooks and Phases 22-24
conda create -p .venv-notebooks python=3.13 scipy=1.15.3 numpy=2.1.3
./.venv-notebooks/bin/pip install -r requirements-notebooks.txt
./.venv-notebooks/bin/python -m ipykernel install --user --name conda-base-py --display-name "Python (conda-base-py)"
```

Phase 25 (Chronos) needs torch, kept out of the notebook env so its pins
can't drift. Build a second env the same way (anywhere outside the repo):

```bash
conda create -p <path>/env-chronos python=3.13 scipy=1.15.3
<path>/env-chronos/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
<path>/env-chronos/bin/pip install -r requirements-foundation.txt
```

Use the default Anaconda channel (`pkgs/main`) for scipy, not conda-forge.
Tests run in base anaconda: `/opt/anaconda3/bin/python3 -m pytest tests/`.
Scripts import as packages, so run them as modules from the repo root, e.g.
`python -m scripts.rolling_origin_eval` (add `--report-only` to rebuild
reports without refitting).

## Gotchas that have already bitten

- **Python 3.13 only.** numpy/pandas pins have no 3.14 wheels; Streamlit Cloud
  must be set to 3.13 in Advanced settings (can't change after deploy).
- **scipy pinned 1.15.3** (>=1.16 breaks statsmodels). numpy pinned 2.1.3
  (numba/shap). Pins live in `requirements*.txt`; don't "upgrade" them.
- **The last published month is never scored** (notebook 03's `shift(-1)`
  target). A vintage ending 2026-11 scores targets through 2026-10.
- **Weather is not reproducible from source.** Open-Meteo revises history in
  place (541 of 1,968 cells changed between pulls). The weather end date is
  `VINTAGE_END` in `scripts/fetch_weather_data.py`; the old table survives
  only in the `vintage-2026-06` tag.
- **`app/shared/data.py` PI80/PI90 are hardcoded** and must match
  `phase15_prediction_interval_summary.csv`; a test enforces it.
- **`shap_importance.csv` and `shap_summary.png`** are generated by
  notebook 05. Don't hand-edit. `phase25_findings.txt` IS hand-written and
  must be updated by hand on a refresh.
- Row order in `data/raw/*.csv` is preserved deliberately by the fetch script.
- The Phase 13 test window is the last 6 months of data and shifts on refresh.
- **Live alerts banner** (`app/shared/alerts.py`): the dashboard's only live
  external source, MTA's GTFS-RT alerts feed at
  `.../Dataservice/mtagtfsfeeds/...` (singular `Dataservice`; the plural path
  returns 403). It hides itself on any failure, so a broken feed is silent.
  Tests set `SIR_ALERTS_OFFLINE=1`.

## Conventions the user expects

- **TDD**: tests first, watch them fail, then implement. Everything committed
  has tests.
- **Every number in README/report is verified against a committed CSV** by
  `tests/test_report_numbers.py` (tables opt in with a `<!-- verify: -->`
  comment). No hand-typed numbers.
- **Humanizer on all user-facing prose**: no em dashes, no AI vocabulary, no
  rule-of-three padding, straight quotes.
- **Wording that changes a claim goes to Chinmay before commit**, not just the
  numbers.
- Commit style: `type: summary` with an explanatory body, ending with the
  `Co-Authored-By: Claude ...` line (user opted in).
- Plans go in `docs/plans/YYYY-MM-DD-name.md` with `- [ ]` checkboxes;
  execute task-by-task and check boxes off.
- Negative results are reported plainly; never tune to manufacture
  significance.
- Dashboard design: dark "Dispatch" layout in MTA colors, no MTA logo; see
  `DESIGN.md`.

## Where things live

- Plans: `docs/plans/`. Open: `2026-09-13-paper-draft.md` (Phase C onward).
  Complete: submission-readiness, data-refresh (2026-07), weather-features,
  data-refresh-2026-11. Deployment + refresh runbook: `docs/deployment.md`.
- Scripts: `scripts/` (fetch_mta_data, fetch_weather_data, weather_features,
  rolling_origin_eval, weather_experiment, autumn_experiment,
  foundation_model_experiment, vintage_comparison).
- Results: `outputs/reports/phase{13,14,15,22,23,24,25}_*`, vintages under
  `outputs/reports/vintages/`, figures in `outputs/figures/`. Notebooks 01-11
  in `notebooks/`.
- Dashboard: `app/` (views + shared). Research page has a Rolling Origin tab.
- Persistent memory for Claude: `~/.claude/projects/.../memory/` (indexed in
  `MEMORY.md`); this handover supersedes older progress notes there.
