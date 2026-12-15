import streamlit as st
import numpy as np
import plotly.graph_objects as go
from shared.styles import page_header, breadcrumb, chart_title, range_chips, rgba, BG_CARD, GREEN, RED
from shared import data
from shared.charts import base_layout, HERO, SECONDARY, TERTIARY

breadcrumb("OTP TRENDS", prev=("views/health.py", "02 System Health"), nxt=("views/forecast.py", "04 AI Forecast"))

tcol, rcol = st.columns([2.7, 2.3])
with tcol:
    page_header("03", "OTP Trends", "The Story So Far")
with rcol:
    st.markdown("<div style='height:34px;'></div>", unsafe_allow_html=True)
    years = range_chips("trends_range", options=("1Y", "3Y", "5Y", "10Y", "All"))

clean = data.load_clean()
df = data.since(clean, years)

chart_title("OTP by Service Category")
series = [("7-Day", HERO, None, 2.5), ("Weekday", SECONDARY, "dot", 1.5), ("Weekend", TERTIARY, "dot", 1.5)]
fig = go.Figure()
for cat, color, dash, w in series:
    d = df[df["Day Time"] == cat]
    kw = dict(fill="tozeroy", fillcolor=rgba(HERO, 0.07)) if cat == "7-Day" else {}
    fig.add_trace(go.Scatter(x=d["Month"], y=d["On-Time Performance"] * 100, name=cat,
                             line=dict(color=color, width=w, dash=dash), **kw))
base_layout(fig, height=260, yrange=[80, 101])
st.plotly_chart(fig, use_container_width=True)

# Month-to-month change grid. Differenced on the full series, then the year
# rows are cut to the selected range, so the first month still has a prior.
chart_title("Month-to-Month Change · 7-Day OTP (pts)")
grid = data.mom_change_grid(clean)
if years:
    grid = grid[grid.index >= df["Month"].min().year]
grid = grid.iloc[::-1]  # newest year on top
z = grid.values
lim = float(np.nanmax(np.abs(z))) if np.isfinite(z).any() else 1.0
text = [["—" if np.isnan(v) else f"{v:+.1f}" for v in row] for row in z]
heat = go.Figure(go.Heatmap(
    z=z, x=list(grid.columns), y=[str(y) for y in grid.index],
    text=text, texttemplate="%{text}", textfont=dict(family="DM Mono, monospace", size=10),
    colorscale=[[0, RED], [0.5, BG_CARD], [1, GREEN]], zmid=0, zmin=-lim, zmax=lim,
    xgap=2, ygap=2, showscale=False,
    hovertemplate="%{x} %{y}: %{text} pts<extra></extra>"))
base_layout(heat, height=60 + 24 * len(grid), pct_axis=False, legend=False)
heat.update_xaxes(side="top", showgrid=False)
heat.update_yaxes(type="category", showgrid=False, autorange="reversed")
st.plotly_chart(heat, use_container_width=True)
st.markdown(
    "<p style=\"font-family:'Barlow',sans-serif;font-size:12px;color:rgba(255,255,255,0.35);margin-top:-8px;\">"
    "Percentage points vs. the previous month. Red = worse, green = better, — = no data. Rows are whole calendar years.</p>",
    unsafe_allow_html=True)

cv_all = data.load_cv_predictions()

_, ccol = st.columns([3, 1.2])
with ccol:
    cv_years = range_chips("cv_range")
cv = data.since(cv_all, cv_years, col="month")

c1, c2 = st.columns(2)
with c1:
    chart_title("Actual vs. Predicted OTP (out-of-sample CV)")
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=cv["month"], y=cv["actual_otp"], name="Actual",
                              line=dict(color=SECONDARY, width=2)))
    fig2.add_trace(go.Scatter(x=cv["month"], y=cv["predicted_otp"], name="Predicted",
                              line=dict(color=HERO, width=1.5, dash="dot")))
    base_layout(fig2, height=230)
    st.plotly_chart(fig2, use_container_width=True)
with c2:
    chart_title("Prediction Residuals Distribution")
    fig3 = go.Figure(go.Histogram(x=cv["residual"], marker_color=SECONDARY, opacity=0.75, nbinsx=30))
    fig3.add_vline(x=0, line_color=rgba(HERO, 0.5), line_dash="dot")
    base_layout(fig3, height=230, pct_axis=False, legend=False)
    fig3.update_xaxes(ticksuffix=" pts")
    st.plotly_chart(fig3, use_container_width=True)

st.markdown(
    "<p style=\"font-family:'Barlow',sans-serif;font-size:12px;color:rgba(255,255,255,0.35);\">"
    "Predictions are out-of-sample from Phase 14 time-series cross-validation: the model never saw "
    f"the months it is predicting. Both charts show {len(cv)} months"
    f"{' (the selected range)' if cv_years else ''}. Residuals in OTP percentage points.</p>",
    unsafe_allow_html=True)
