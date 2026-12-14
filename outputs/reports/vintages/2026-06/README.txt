Archived results for the 2006-01 to 2026-06 data vintage
=========================================================

Source: data.ny.gov Socrata dataset fccm-griq, retrieved 2026-08-16.
Git tag: vintage-2026-06 (the repository exactly as it stood on this vintage,
including the raw data, notebooks and figures).

These are copies of outputs/reports/ (plus the Phase 22 and Phase 25
prediction files) taken on 2026-12-14, immediately before the data was
refreshed to the 2026-11 vintage. The live files under outputs/reports/ are
regenerated on every refresh; these are not, and tests/test_vintage_archive.py
pins the values the paper quotes from them.

Headline on this vintage: 119 one-step rolling origins, last target 2026-05.
SARIMA 1.372, Prophet 1.488, XGBoost 1.523 MAE (statistically tied); Chronos-2
1.236 and Chronos-Bolt 1.239 (Phase 25). Phase 13 single six-month window:
XGBoost 1.6456, third of six.

Plan: docs/plans/2026-12-01-data-refresh-2026-11.md (Task 1).
