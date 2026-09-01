# Session Handover

**Written 2026-09-01 at commit `89f20a3`. Read this first in a new session.**
Working tree clean, everything pushed, CI green, 91 tests passing.

## The project in one paragraph

Forecasting next-month Staten Island Railway on-time performance (7-Day OTP,
without boat) from 20 years of MTA open data. Live Streamlit dashboard at
https://staten-island-otp-forecasting.streamlit.app, repo
`naringrekarchinmay/staten-island-otp-forecasting`, pytest + GitHub Actions
CI. The user (Chinmay, works in transit analytics) is writing a **paper** with
Dr. Vaida; the target was August 2026, so it is now overdue and the report
rewrite is the priority.

## The honest headline (frozen for the paper)

Data frozen at vintage **2006-01 to 2026-06** (Socrata `fccm-griq`, retrieved
2026-08-16). **Do not refresh the MTA data** until the paper is submitted.

Rolling-origin evaluation, 119 one-step-ahead forecasts, paired Wilcoxon
(`outputs/reports/phase22_*`):

| Model | MAE | vs XGBoost |
|---|--:|---|
| SARIMA | 1.372 | tie, p=0.05 |
| Prophet | 1.488 | tie, p=0.69 |
| XGBoost | 1.523 | reference |
| Naive / 3-mo MA / 6-mo MA | 2.18 / 2.27 / 2.31 | XGBoost better, p<=0.03 |

**Claim: XGBoost, SARIMA and Prophet are statistically indistinguishable; all
three beat the simple baselines by ~30%.** The old "XGBoost beats baselines by
18.7%" claim was a single-window artifact (6 test points, horizon mismatch) and
reversed when 5 months of new data arrived. That fragility is now the paper's
methods contribution. Intervals: 79.5% / 89.7% observed coverage at 80/90%.

## Three findings beyond the headline

1. **Weather does NOT help (Phase 23, negative).** Monthly snow/precip/temp
   added to XGBoost: oracle +0.073 worse (p=0.87), operational +0.239 worse
   (p=0.22). Even with foreknowledge, snow doesn't explain missed OTP; high-snow
   months don't consistently have bad OTP (Mar 2018: 59 cm, forecast fine).
   `scripts/weather_experiment.py`, `phase23_*`. Operational vs oracle framing
   must never be blurred (see `docs/plans/2026-08-16-weather-features.md`).
2. **The real seasonal driver is November (Phase 24).** Mean OTP 87.8% vs 96.2%
   rest of year, worst month in 19 of 21 years, no trend (autumn slippery-rail
   season + Sandy 2012). A leakage-free `is_autumn` flag (target month Oct/Nov)
   significantly improves the forecast: **1.523 -> 1.390, -8.7%, p=0.007.**
   CRUCIAL NUANCE: the gain comes 100% from the 99 non-autumn origins;
   November itself stays unpredictable. It is regime isolation, not autumn
   prediction. `scripts/autumn_experiment.py`, `phase24_*`.
3. **Feb 2026 snowstorm** (OTP 94%, 30 cm snow) is a real disruption but is not
   predictable from monthly weather even in hindsight.

## Parked decision (recommendation: do NOT adopt)

`is_autumn` is documented but **not** adopted into the base model. Adopting it
would re-open every frozen number mid-paper for zero change in conclusion
(1.39 vs SARIMA 1.37 is still a tie). Keep it as Phase 24; revisit after
submission as the production forecaster.

## Immediate next steps, in order

1. **Scope and execute the report rewrite** (`reports/final_report.md`). It
   carries a "superseded" banner and still describes the old 2026-01 /
   +18.7% story. Write a plan like the previous ones
   (`docs/plans/`), then rewrite against the frozen numbers above. This is
   the only thing blocking the paper.
2. **Send Dr. Vaida a short update.** The earlier email draft (scratchpad, now
   gone) said +18.7% and called weather "planned"; the story changed
   materially (tie -> weather null -> autumn win). Regenerate a concise update.
3. Draft the paper with her.
4. Loose end: GitHub repo **About** field (website/description/topics) is
   still empty; `gh` is not installed, so it needs the browser.
5. Later, optional: adopt `is_autumn` in the dashboard post-submission; test
   daily storm-level weather as a new phase.

## Environment: FIRST THING TO FIX in a new session

The notebooks declare kernel `conda-base-py`. That kernelspec
(`~/Library/Jupyter/kernels/conda-base-py`) points at a **session scratchpad
venv that no longer exists.** The base anaconda env (`/opt/anaconda3`) is
broken for SHAP (numpy drifted to 2.2.6; numba needs <=2.1). Recreate a
persistent venv and repoint the kernel before running any notebook:

```bash
cd "/Users/chinmaynaringrekar/Projects/Staten Island OTP forcasting"
python3 -m venv .venv-notebooks
./.venv-notebooks/bin/pip install -r requirements-notebooks.txt
./.venv-notebooks/bin/python -m ipykernel install --user --name conda-base-py --display-name "Python (conda-base-py)"
```

(Add `.venv-notebooks/` to `.gitignore` if it isn't.) Tests run fine in base
anaconda: `/opt/anaconda3/bin/python3 -m pytest tests/`. Experiment scripts
import as packages, so run them as modules from repo root:
`python -m scripts.weather_experiment`, `python -m scripts.autumn_experiment`
(add `--report-only` to rebuild reports without the slow refit).

## Gotchas that have already bitten

- **Python 3.13 only.** numpy/pandas pins have no 3.14 wheels; Streamlit Cloud
  must be set to 3.13 in Advanced settings (can't change after deploy).
- **scipy pinned 1.15.3** (>=1.16 breaks statsmodels). numpy pinned 2.1.3
  (numba/shap). Pins live in `requirements*.txt`; don't "upgrade" them.
- **`app/shared/data.py` PI80/PI90 are hardcoded** and must match
  `phase15_prediction_interval_summary.csv`; a test enforces it.
- **`shap_importance.csv` and `shap_summary.png`** are now generated by
  notebook 05 (they used to be hand-made/blank). Don't hand-edit.
- Row order in `data/raw/*.csv` is preserved deliberately by the fetch script.
- The Phase 13 test window is the last 6 months of data and shifts on refresh.

## Conventions the user expects

- **TDD**: tests first, watch them fail, then implement. Everything committed
  has tests (91 now).
- **Every number in README/report is verified against a committed CSV** by a
  mechanical check before committing. No hand-typed numbers.
- **Humanizer on all user-facing prose**: no em dashes, no AI vocabulary, no
  rule-of-three padding, straight quotes.
- Commit style: `type: summary` with an explanatory body; **include**
  `Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>` (user opted in).
- Plans go in `docs/plans/YYYY-MM-DD-name.md` with `- [ ]` checkboxes;
  execute task-by-task and check boxes off.
- Negative results are reported plainly; never tune to manufacture
  significance.

## Where things live

- Plans: `docs/plans/` (submission-readiness, data-refresh, weather-features;
  all complete). Deployment + refresh runbook: `docs/deployment.md`.
- Scripts: `scripts/` (fetch_mta_data, fetch_weather_data, weather_features,
  rolling_origin_eval, weather_experiment, autumn_experiment).
- Results: `outputs/reports/phase{13,14,15,22,23,24}_*.csv`, figures in
  `outputs/figures/`. Notebooks 01-11 in `notebooks/`.
- Dashboard: `app/` (views + shared). Research page has a Rolling Origin tab.
- Persistent memory for Claude: `~/.claude/projects/.../memory/` (indexed in
  `MEMORY.md`); this handover supersedes older progress notes there.
