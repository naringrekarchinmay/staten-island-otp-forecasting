# DESIGN.md

**Direction:** "Dispatch" — dark command-center. Source of truth: `design_handoff/README.md` (in the design bundle) + `SIR OTP Templates.dc.html`.

## Tokens (MTA colors on the dark layout, since 2026-12)
- Backgrounds: main `#0c1824`, sidebar `#0e1f30`, chart/card inner `#0a1520`
- MTA blue `#0039a6`: **filled surfaces with white text only** (SIR route bullet, Plotly hover label). Too dark (~1.8:1) for lines or thin borders on this background.
- Sky `#4f8fe0` (lighter MTA blue): secondary series, metric-card top borders, active nav pill, alert banner edge, selected range chip
- Yellow `#fccc0a` (MTA N/Q/R/W): hero series, highlighted KPI (`st.container(key="hero_*")`), page-number bullets, Streamlit primary
- Purple `#b933ad` (7 line): tertiary series
- Text: primary `#ffffff`, secondary `rgba(255,255,255,0.45)`, muted labels `#2e5a6e`/`#245060`
- Semantic: success `#22c55e`, danger `#ef4444`, warning `#f59e0b`
- Borders: `rgba(255,255,255,0.05–0.08)`; card radius 8px; chips 3–4px
- Use the tokens in `app/shared/styles.py` (`rgba(hex, a)` for fills), never hex literals in views.
- **No MTA logo or wordmark.** Our own "SIR" route bullet, and the top strip says "Independent project · Not an official MTA service".

## Type
- Display/headings/KPI values: Barlow Condensed 700/800, uppercase, 0.04em tracking (page title 38px, hero up to 80px)
- Body: Barlow 400/500, 12–15px
- Data labels/eyebrows: DM Mono 400/500, 8–11px, uppercase, 0.08–0.16em tracking (this is the handoff's deliberate kicker system, used as designed)

## Charts (Plotly)
- `paper_bgcolor` and `plot_bgcolor` `#0a1520`, grid `rgba(255,255,255,0.04)`, font `rgba(255,255,255,0.45)`
- Series colors from `shared.charts`: `HERO` (yellow, filled area), `SECONDARY` (sky, dotted), `TERTIARY` (purple, dotted); dotted red threshold lines at 90%
- Range chips (`range_chips()`): 1Y / 3Y / All (Trends adds 5Y / 10Y). They filter charts only; KPIs stay on the full series.
- Month-to-month grid (Trends): diverging red → card bg → green heatmap with signed point labels.

## Structure
- Entry `app/streamlit_app.py` + `app/views/*.py` via `st.navigation`; shared helpers in `app/shared/`
- Sidebar: blue SIR route bullet, uppercase nav (active page via keyed `nav_<url>` containers), live-status footer
- Every page: disclaimer strip + live SIR alerts banner (`shared/alerts.py`, MTA GTFS-RT, cached 5 min, hidden on feed failure)
- KPI rows via styled `st.metric` with sky top border; first metric yellow (`hero_*` key)
