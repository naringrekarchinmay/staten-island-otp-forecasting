# PRODUCT.md

**Product:** SIR OTP Intelligence Platform — a 6-page Streamlit dashboard forecasting Staten Island Railway on-time performance with XGBoost, SHAP explainability, and prediction intervals.

**Register:** product (dashboard/tool — design serves the task).

**Users:** transit planners and course evaluators reviewing reliability trends, forecasts, and model validation evidence.

**Narrative arc:** Home (hero + chapters) → System Health → OTP Trends → AI Forecast → Scenario Lab → Research.

**Data ground truth:** monthly MTA open data 2006–2026; headline metrics from Phase 14, 15 and 22 artifacts in `outputs/reports/` (rolling-origin XGBoost MAE 1.51 pts, CV MAE 2.08, in-sample 80/90% interval coverage 80.0/90.0%). All displayed numbers must come from repo artifacts — never invent metrics. The one exception is the live SIR alerts banner, read from MTA's public GTFS-realtime alerts feed (no key) and hidden whenever the feed can't be reached.

**Constraints:** Streamlit 1.45 + Plotly only; run from repo root (`streamlit run app/streamlit_app.py`); no model retraining; keep target phrasing "next-month 7-Day On-Time Performance (without boat)".
