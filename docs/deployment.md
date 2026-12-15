# Deploying to Streamlit Community Cloud

The repository is deploy-ready: all data/model artifacts are committed, every
file path is relative, and the root `requirements.txt` holds only the app
runtime (no Prophet/cmdstan build in the cloud).

## One-time setup (manual, in the browser)

1. Go to **https://share.streamlit.io** and sign in with the GitHub account
   that owns `naringrekarchinmay/staten-island-otp-forecasting`.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Fill in:
   - **Repository:** `naringrekarchinmay/staten-island-otp-forecasting`
   - **Branch:** `main`
   - **Main file path:** `app/streamlit_app.py`
   - **App URL:** pick a slug, e.g. `staten-island-otp` (→ `https://staten-island-otp.streamlit.app`)
4. **Required, do not skip:** click **Advanced settings** and set
   **Python version = 3.13**. The pinned `numpy`/`pandas` wheels only exist
   up to Python 3.13 (cp313); if the build lands on 3.14 it will try to
   compile numpy/pandas from source and hang at "Your app is in the oven"
   forever. Streamlit Cloud cannot change the Python version after deploy and
   does not read a `runtime.txt`, so this must be set here. No secrets needed.
5. Click **Deploy**. With Python 3.13 it installs prebuilt wheels (no
   compiling) and is live in ~2 minutes.

> If an app is already stuck on 3.14: delete it (**⋮ → Delete app**) and
> redeploy from step 2; the version is fixed at first deploy and can only be
> changed by redeploying.

## After it goes live

- Paste the public URL back here and I'll verify all 6 pages render on the
  live container (Home, System Health, Trends, AI Forecast, Scenario Lab,
  Research), then add the link + badge to the README (Phase 4).
- Set the GitHub repo **About** → website field to the same URL.

## Redeploys

Streamlit Cloud auto-redeploys on every push to `main`. To force a rebuild
(e.g. after changing `requirements.txt`), use **Manage app → Reboot**.

## Refreshing the data

The committed dataset is a frozen snapshot: currently **2006-01 to 2026-11**,
MTA `fccm-griq` retrieved 2026-12-14. Do not refresh while a paper draft
quotes numbers. When the MTA publishes new months and you do want them, this
is the whole procedure (it was last run as
`docs/plans/2026-12-01-data-refresh-2026-11.md`, which has the details).

1. **Build the environments.** The pip wheel for scipy 1.15.3 fails to load
   on macOS 27, so both are conda environments using scipy from the default
   Anaconda channel (`pkgs/main`), with every other pin unchanged:

   ```bash
   # Notebooks and Phases 22 to 24
   conda create -p .venv-notebooks python=3.13 scipy=1.15.3 numpy=2.1.3
   ./.venv-notebooks/bin/pip install -r requirements-notebooks.txt
   ./.venv-notebooks/bin/python -m ipykernel install --user --name conda-base-py --display-name "Python (conda-base-py)"

   # Phase 25 (Chronos), kept separate so torch can't move the notebook pins
   conda create -p <path>/env-chronos python=3.13 scipy=1.15.3
   <path>/env-chronos/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
   <path>/env-chronos/bin/pip install -r requirements-foundation.txt
   ```

   Before refreshing, prove the environment reproduces the committed results:
   `python -m scripts.rolling_origin_eval --report-only` (and the same for
   `weather_experiment` and `autumn_experiment`) should leave the phase CSVs
   unchanged at 4 decimal places.

2. **Archive the current vintage** so the paper can still cite it. Tag the
   commit and copy the result files:

   ```bash
   git tag -a vintage-YYYY-MM -m "Frozen data vintage 2006-01 to YYYY-MM, retrieved <date>"
   git push origin vintage-YYYY-MM
   mkdir -p outputs/reports/vintages/YYYY-MM
   cp outputs/reports/phase* outputs/reports/shap_importance.csv outputs/reports/vintages/YYYY-MM/
   ```

   Add a `README.txt` there with the vintage and retrieval date, and extend
   `tests/test_vintage_archive.py` to pin the values the paper quotes.

3. **Fetch the new months** (dry-run first; check no old row was revised):

   ```bash
   python scripts/fetch_mta_data.py --dry-run
   python scripts/fetch_mta_data.py
   ```

   Then move the weather data to the same last month: set `VINTAGE_END` in
   `scripts/fetch_weather_data.py` to the last day of the new month and run
   `python scripts/fetch_weather_data.py`. Open-Meteo revises its history in
   place, so expect small changes to old months too and record them.
   `tests/test_weather_fetch.py` checks the weather table ends on the last MTA
   month.

4. **Re-run notebooks 01 to 09, then 11** (cleaned data, features, model,
   Phases 13 to 15, weather features):

   ```bash
   ./.venv-notebooks/bin/python -m nbconvert --to notebook --execute --inplace \
     notebooks/0[1-9]_*.ipynb notebooks/11_*.ipynb
   ```

5. **Re-run Phases 22 to 25 in full** (not `--report-only`), then compare the
   vintages:

   ```bash
   ./.venv-notebooks/bin/python -m scripts.rolling_origin_eval      # Phase 22
   ./.venv-notebooks/bin/python -m scripts.weather_experiment       # Phase 23
   ./.venv-notebooks/bin/python -m scripts.autumn_experiment        # Phase 24
   <path>/env-chronos/bin/python -m scripts.foundation_model_experiment  # Phase 25
   ./.venv-notebooks/bin/python -m scripts.vintage_comparison
   ```

   `scripts/vintage_comparison.py` is written for the 2026-06 vs 2026-11 pair:
   update its archive folder, output file names and first-new-origin constant
   for the new pair (and its tests), then write a short `vintage_YYYY-MM_notes.txt` saying
   which conclusions held and which moved before touching any prose.

6. **Propagate the numbers.** Update `app/shared/data.py` (the PI constants),
   the README and `outputs/reports/phase25_findings.txt` (hand-written).
   `pytest tests/` is the drift detector: `test_report_numbers.py` fails on
   every stale README number and `test_pi_constants_match_phase15_artifact` on
   stale PI constants. Wording that changes a claim, not just a number, needs
   the author's review.

7. **Commit, push, and verify the live pages.** Streamlit Cloud redeploys on
   push.

**A refresh changes every headline metric.** The last published month is
never scored (the target is next month's OTP), so a vintage ending in month M
scores targets through M-1. The Phase 13 window is the last six months of the
series and moves with the data: across the 2026-01, 2026-06 and 2026-11
vintages it ranked XGBoost first, third, then first again.

## Notes

- The dashboard reads committed artifacts under `data/`, `models/`, and
  `outputs/`. The one exception is the SIR alerts banner, which fetches MTA's
  public GTFS-realtime alerts feed (no key, cached 5 minutes) and hides itself
  if the feed can't be reached.
- To reproduce the notebooks locally, install the full stack instead:
  `pip install -r requirements-notebooks.txt`.
