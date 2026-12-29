import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from shared.styles import page_header, breadcrumb, chart_title, rgba, YELLOW as HERO, SKY
from shared import data
from shared.charts import base_layout

breadcrumb("RESEARCH", prev=("views/scenario.py", "05 Scenario Lab"))
page_header("06", "Research", "The Science Behind It",
            "How the forecaster is validated against baselines. Target: next-month 7-Day "
            "On-Time Performance (without boat). All numbers from saved research artifacts.")

tabRO, tab13, tab14, tab15 = st.tabs(
    ["Rolling Origin", "Single Window", "Cross-Validation", "Intervals"])

# Robust comparison: many one-step-ahead forecasts, every model on the same task.
TOP_GROUP = {"XGBoost", "SARIMA", "Prophet"}
with tabRO:
    ro = data.load_report("phase22_rolling_origin_summary.csv").copy()
    paired = data.load_report("phase22_rolling_origin_paired_vs_xgboost.csv")
    n_origins = int(ro["N"].iloc[0])

    st.dataframe(
        ro[["Model", "MAE", "RMSE", "MedianAE", "MaxAE", "WinRate"]].style.apply(
            lambda r: [f"background-color: {rgba(HERO, 0.12)}"] * len(r)
            if r["Model"] in TOP_GROUP else [""] * len(r), axis=1)
          .format({"MAE": "{:.3f}", "RMSE": "{:.3f}", "MedianAE": "{:.3f}",
                   "MaxAE": "{:.2f}", "WinRate": "{:.1f}%"}),
        use_container_width=True, hide_index=True)

    chart_title(f"Mean Absolute Error across {n_origins} one-step-ahead forecasts (pts)")
    colors = [HERO if m in TOP_GROUP else rgba(SKY, 0.6) for m in ro["Model"]]
    fig = go.Figure(go.Bar(x=ro["Model"], y=ro["MAE"], marker_color=colors))
    base_layout(fig, height=250, pct_axis=False, legend=False)
    fig.update_xaxes(tickfont=dict(size=10))
    st.plotly_chart(fig, use_container_width=True)

    p = paired.set_index("Model")["p_value"]
    st.info(
        f"Each model makes {n_origins} one-step-ahead forecasts on the same task, using only "
        "prior data at every origin. No paired Wilcoxon test separates XGBoost from the other "
        f"two top models (Prophet p = {p['Prophet']:.2f}, SARIMA p = {p['SARIMA']:.2f}). All three "
        "have lower error than the naive and moving-average baselines, though XGBoost's margin "
        f"over naive is borderline (p = {p['Naive']:.2f}). The honest reading is a three-way tie "
        "at the top, not a single winner.")

# Illustrative single hold-out. Kept for continuity, but underpowered: six
# points cannot reliably rank six models, which is why the rolling-origin tab
# is the primary evidence.
with tab13:
    p13 = data.load_report("phase13_model_comparison.csv").copy()
    p13 = p13.sort_values("MAE").reset_index(drop=True)
    p13.insert(1, "Rank", range(1, len(p13) + 1))
    best = p13.loc[0, "Model"]
    st.dataframe(
        p13.style.apply(lambda r: [f"background-color: {rgba(HERO, 0.12)}"] * len(r)
                        if r["Model"] == best else [""] * len(r), axis=1)
           .format({"MAE": "{:.4f}", "RMSE": "{:.4f}", "R2": "{:.4f}", "MAPE": "{:.4f}"}),
        use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    for col, metric in ((c1, "MAE"), (c2, "RMSE")):
        with col:
            chart_title(f"Single-Window {metric} (pts, lower is better)")
            colors = [HERO if m == best else rgba(SKY, 0.6) for m in p13["Model"]]
            fig = go.Figure(go.Bar(x=p13["Model"], y=p13[metric], marker_color=colors))
            base_layout(fig, height=230, pct_axis=False, legend=False)
            fig.update_xaxes(tickfont=dict(size=9))
            st.plotly_chart(fig, use_container_width=True)

    months = pd.to_datetime(pd.read_csv(
        data.ROOT / "outputs/predictions/phase13_baseline_predictions.csv")["month"])
    vintages = data.load_report("vintage_phase13_rankings.csv")
    ranks = vintages[vintages["Model"] == "XGBoost Fair"].sort_values("Vintage")["Rank"]
    ordinal = {1: "1st", 2: "2nd", 3: "3rd"}
    st.warning(
        f"One six-month hold-out ({months.min():%b %Y} to {months.max():%b %Y}). With only six "
        "points this ranking is not reliable: across three data vintages XGBoost ranked "
        f"{', '.join(ordinal.get(r, f'{r}th') for r in ranks)}. See the Rolling Origin tab for "
        "the comparison that holds up.")

with tab14:
    folds = data.load_report("phase14_timeseries_cv_results.csv")
    summary = data.load_report("phase14_timeseries_cv_summary.csv")
    st.dataframe(summary.style.format({"Mean": "{:.4f}", "Standard_Deviation": "{:.4f}",
                                       "Minimum": "{:.4f}", "Maximum": "{:.4f}"}),
                 use_container_width=True, hide_index=True)
    c1, c2 = st.columns(2)
    with c1:
        chart_title("MAE by Chronological Fold")
        fig = go.Figure(go.Bar(x=folds["Fold"], y=folds["MAE"],
                               marker_color=[rgba(SKY, 0.6)] * 4 + [HERO]))
        base_layout(fig, height=230, pct_axis=False, legend=False)
        fig.update_xaxes(title="Fold (1 = earliest era)", dtick=1)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        chart_title("Error vs. Training History")
        fig = go.Figure(go.Scatter(x=folds["Train_Rows"], y=folds["MAE"], mode="lines+markers",
                                   line=dict(color=HERO, width=2.5)))
        base_layout(fig, height=230, pct_axis=False, legend=False)
        fig.update_xaxes(title="Training rows available")
        st.plotly_chart(fig, use_container_width=True)
    cv = summary.set_index("Metric").loc["MAE"]
    st.info(f"Average MAE {cv['Mean']:.2f} ± {cv['Standard_Deviation']:.2f} pts across {len(folds)} "
            "expanding-window folds. Accuracy improves with training history (fold 1: "
            f"{folds['MAE'].iloc[0]:.2f} → fold {len(folds)}: {folds['MAE'].iloc[-1]:.2f}), so the "
            "model is most trustworthy in the recent era where history is longest.")

with tab15:
    p15 = data.load_report("phase15_prediction_interval_summary.csv")
    st.dataframe(p15.style.format({"Lower_Residual_Bound": "{:.4f}", "Upper_Residual_Bound": "{:.4f}",
                                   "Coverage_Percentage": "{:.2f}", "Average_Interval_Width": "{:.4f}"}),
                 use_container_width=True, hide_index=True)
    chart_title("In-sample vs. Expected Coverage")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=["80% Interval", "90% Interval"], y=[80, 90], name="Expected",
                         marker_color=rgba(SKY, 0.5)))
    fig.add_trace(go.Bar(x=["80% Interval", "90% Interval"], y=list(p15["Coverage_Percentage"]),
                         name="Observed", marker_color=HERO))
    base_layout(fig, height=240, pct_axis=False)
    fig.update_yaxes(range=[0, 100], ticksuffix="%")
    st.plotly_chart(fig, use_container_width=True)
    oos = data.load_report("phase27_interval_coverage.csv")
    xgb = oos[oos["Model"] == "XGBoost"].set_index("Level")["Coverage_Percentage"]
    spread = oos.groupby("Level")["Coverage_Percentage"].agg(["min", "max"])
    st.info(
        f"Coverage of {p15['Coverage_Percentage'].iloc[0]:.1f}% and "
        f"{p15['Coverage_Percentage'].iloc[1]:.1f}% is in-sample, so it does not show calibration. "
        "A separate out-of-sample check on rolling-origin errors gave XGBoost "
        f"{xgb[80]:.0f}% and {xgb[90]:.0f}% (all six models: {spread.loc[80, 'min']:.0f}% to "
        f"{spread.loc[80, 'max']:.0f}% and {spread.loc[90, 'min']:.0f}% to "
        f"{spread.loc[90, 'max']:.0f}%). A 96% point forecast has an 80% band of roughly "
        f"{96 + data.PI80[0]:.1f}% to {min(96 + data.PI80[1], 100):.1f}%.")

st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
chart_title("AI Explainability — Top Operational Drivers (mean |SHAP|)")
shap_imp = data.load_report("shap_importance.csv").head(6).iloc[::-1]
colors = [rgba(SKY, 0.5)] * 5 + [HERO]
fig = go.Figure(go.Bar(x=shap_imp["MeanAbsSHAP"], y=shap_imp["Feature"], orientation="h",
                       marker_color=colors))
base_layout(fig, height=220, pct_axis=False, legend=False)
fig.update_yaxes(gridcolor="rgba(255,255,255,0)")
st.plotly_chart(fig, use_container_width=True)
st.markdown(
    "<p style=\"font-family:'Barlow',sans-serif;font-size:12px;color:rgba(255,255,255,0.35);\">"
    "Seasonality (month number) ranks first, followed by the current delay rate and then "
    "long-run era effects — drivers a transit planner would recognize.</p>", unsafe_allow_html=True)
