"""
Global Food Security Early Warning System
==========================================
Spatiotemporal Forecasting of Agricultural Failure and Famine Risk

Interactive Streamlit dashboard integrating:
  • Satellite-derived NDVI / EVI vegetation anomaly monitoring
  • Agricultural Climate Stress Index (ACSI)
  • Precipitation anomaly and soil-moisture deficit tracking
  • Conflict proximity and market-accessibility overlay
  • ML-based IPC phase forecasting (6 months ahead)
  • Spatial autocorrelation and LISA hotspot analysis
  • WFP food-aid coverage evaluation

Author: Portfolio project — Global Food Security EWS
"""

import sys, os

# ── Path resolution ───────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from config import COUNTRIES, IPC_COLORS, IPC_LABELS, PALETTE
from data.demo_data import generate_panel, get_latest_snapshot, get_country_series
from analysis.acsi import acsi_components, rolling_acsi
from analysis.forecasting import (
    train_forecast_model,
    generate_forecasts,
    latest_country_forecast,
    feature_importance,
)
from analysis.spatial_stats import run_spatial_analysis
from utils.visualization import (
    choropleth_map,
    ipc_choropleth,
    ndvi_anomaly_chart,
    precipitation_chart,
    acsi_time_series,
    ipc_area_chart,
    forecast_probability_bar,
    forecast_timeline,
    acsi_breakdown_bar,
    lisa_choropleth,
    feature_importance_chart,
    radar_chart,
)


# ─────────────────────────────────────────────────────────────────────────────
# Page configuration
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Global Food Security EWS",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS overrides ─────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Global ── */
    html, body, [class*="css"] {
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }
    .main .block-container {
        padding-top: 1rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    /* ── Metric cards ── */
    .kpi-card {
        background: linear-gradient(135deg, #1e1e2e 0%, #16213e 100%);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px;
        padding: 18px 22px;
        text-align: center;
        box-shadow: 0 4px 16px rgba(0,0,0,0.4);
    }
    .kpi-value {
        font-size: 2.2rem;
        font-weight: 700;
        line-height: 1;
        margin-bottom: 4px;
    }
    .kpi-label {
        font-size: 0.78rem;
        color: #8888aa;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .kpi-delta {
        font-size: 0.80rem;
        margin-top: 4px;
    }

    /* ── Section headers ── */
    .section-header {
        color: #e0e0e0;
        font-size: 1.05rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        margin-bottom: 4px;
        padding-bottom: 4px;
        border-bottom: 2px solid #1a6b3a;
        display: inline-block;
    }

    /* ── Alert box ── */
    .alert-box {
        background: rgba(200, 0, 0, 0.12);
        border-left: 4px solid #C80000;
        border-radius: 6px;
        padding: 10px 16px;
        margin-bottom: 6px;
        font-size: 0.85rem;
    }

    /* ── Info box ── */
    .info-box {
        background: rgba(46, 204, 113, 0.08);
        border-left: 4px solid #2ecc71;
        border-radius: 6px;
        padding: 10px 16px;
        margin-bottom: 6px;
        font-size: 0.85rem;
    }

    /* ── Metric highlight ── */
    div[data-testid="metric-container"] {
        background: rgba(30,30,46,0.6);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 10px;
        padding: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────────────
# Cached data loaders
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner="Generating panel dataset…")
def load_data() -> pd.DataFrame:
    df = generate_panel(seed=42)
    df = rolling_acsi(df, window=3)
    return df


@st.cache_data(show_spinner="Training forecasting model…")
def load_model(_df):
    model, feat_df, feat_cols, report = train_forecast_model(_df)
    forecasts = generate_forecasts(model, feat_df, feat_cols, forecast_from="2025-01-01")
    fi = feature_importance(model, feat_cols)
    return model, feat_df, feat_cols, report, forecasts, fi


@st.cache_data(show_spinner="Running spatial analysis…")
def load_spatial(_snapshot):
    return run_spatial_analysis(_snapshot, variable="acsi")


# ─────────────────────────────────────────────────────────────────────────────
# Load everything
# ─────────────────────────────────────────────────────────────────────────────

df = load_data()
snapshot = get_latest_snapshot(df)

model, feat_df, feat_cols, model_report, forecasts, fi_df = load_model(df)
spatial = load_spatial(snapshot)


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(
        """
        <div style='text-align:center; padding-bottom:10px;'>
          <div style='font-size:2rem;'>🌾</div>
          <div style='font-size:1.1rem; font-weight:700; color:#2ecc71;'>
            Food Security EWS
          </div>
          <div style='font-size:0.72rem; color:#8888aa; margin-top:2px;'>
            Early Warning System · East Africa & Yemen
          </div>
        </div>
        <hr style='border-color:rgba(255,255,255,0.08);'>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**Date range**")
    all_dates = sorted(df["date"].unique())
    date_min = pd.Timestamp(all_dates[0])
    date_max = pd.Timestamp(all_dates[-1])

    start_date, end_date = st.select_slider(
        "Select period",
        options=[d.strftime("%Y-%m") for d in all_dates],
        value=(all_dates[0].strftime("%Y-%m"), all_dates[-1].strftime("%Y-%m")),
        label_visibility="collapsed",
    )

    st.markdown("**Country filter**")
    country_options = {prof["name"]: iso for iso, prof in COUNTRIES.items()}
    selected_names = st.multiselect(
        "Countries",
        options=list(country_options.keys()),
        default=list(country_options.keys()),
        label_visibility="collapsed",
    )
    selected_isos = [country_options[n] for n in selected_names] if selected_names else list(COUNTRIES.keys())

    st.markdown("**Focus country (detail views)**")
    focus_name = st.selectbox(
        "Focus country",
        options=selected_names if selected_names else list(country_options.keys()),
        index=0,
        label_visibility="collapsed",
    )
    focus_iso = country_options.get(focus_name, "SOM")

    st.markdown("**Map layer**")
    map_layer = st.radio(
        "Map layer",
        options=["ACSI", "IPC Phase", "NDVI Anomaly", "Conflict Intensity", "Market Access"],
        index=0,
        label_visibility="collapsed",
    )

    st.markdown("<hr style='border-color:rgba(255,255,255,0.08);'>", unsafe_allow_html=True)
    st.markdown(
        """
        <div style='font-size:0.72rem; color:#666688; text-align:center;'>
          Data: Synthetic demo based on MODIS, CHIRPS,<br>
          ACLED, WFP & IPC public frameworks.<br>
          <br>
          Model: Random Forest (300 trees) · 6-month horizon<br>
          Trained 2019–2023 · Validated 2024
        </div>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Filter data
# ─────────────────────────────────────────────────────────────────────────────

start_ts = pd.Timestamp(start_date + "-01")
end_ts = pd.Timestamp(end_date + "-01")

df_filt = df[
    (df["date"] >= start_ts)
    & (df["date"] <= end_ts)
    & (df["iso_a3"].isin(selected_isos))
].copy()

snap_filt = snapshot[snapshot["iso_a3"].isin(selected_isos)].copy()
focus_series = get_country_series(df_filt, focus_iso)
focus_country = focus_series["country"].iloc[0] if not focus_series.empty else focus_name


# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    """
    <div style='margin-bottom:0.5rem;'>
      <span style='font-size:1.8rem; font-weight:800; color:#e0e0e0;'>
        🌍 Global Food Security Early Warning System
      </span><br>
      <span style='font-size:0.88rem; color:#8888aa;'>
        Spatiotemporal Forecasting of Agricultural Failure and Famine Risk
        &nbsp;·&nbsp; East Africa &amp; Yemen
        &nbsp;·&nbsp; 2019 – 2025
      </span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Active alerts ─────────────────────────────────────────────────────────────
high_risk = snap_filt[snap_filt["ipc_phase"] >= 4]
if not high_risk.empty:
    alert_names = ", ".join(high_risk.sort_values("ipc_phase", ascending=False)["country"])
    st.markdown(
        f"""<div class='alert-box'>
        ⚠️ <b>ACTIVE ALERTS</b> — IPC Phase 4–5 (Emergency / Famine risk) detected in:
        <b>{alert_names}</b>
        </div>""",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# KPI row
# ─────────────────────────────────────────────────────────────────────────────

k1, k2, k3, k4, k5 = st.columns(5)

n_high_risk = int((snap_filt["ipc_phase"] >= 3).sum())
total_insecure = round(snap_filt["pop_food_insecure"].sum(), 1)
avg_acsi = round(snap_filt["acsi"].mean(), 3)
avg_conflict = round(snap_filt["conflict_intensity"].mean(), 3)
forecast_alerts = 0
if not forecasts.empty:
    latest_fc = forecasts.sort_values("date").groupby("iso_a3").last().reset_index()
    latest_fc = latest_fc[latest_fc["iso_a3"].isin(selected_isos)]
    forecast_alerts = int((latest_fc["predicted_phase"] >= 4).sum())

def kpi(col, value, label, color="#2ecc71", delta=None):
    delta_html = f"<div class='kpi-delta' style='color:#8888aa;'>{delta}</div>" if delta else ""
    col.markdown(
        f"""<div class='kpi-card'>
          <div class='kpi-value' style='color:{color};'>{value}</div>
          <div class='kpi-label'>{label}</div>
          {delta_html}
        </div>""",
        unsafe_allow_html=True,
    )

kpi(k1, n_high_risk, "Countries at Crisis+", color="#e74c3c" if n_high_risk >= 3 else "#f39c12")
kpi(k2, f"{total_insecure:.1f}M", "Population Food Insecure", color="#e67e22")
kpi(k3, f"{avg_acsi:.3f}", "Avg ACSI Score", color="#e74c3c" if avg_acsi > 0.55 else "#f39c12")
kpi(k4, f"{avg_conflict:.3f}", "Avg Conflict Intensity", color="#c0392b" if avg_conflict > 0.4 else "#e0e0e0")
kpi(k5, forecast_alerts, "6-Month Forecast Alerts", color="#e74c3c" if forecast_alerts >= 2 else "#f39c12")

st.markdown("<div style='margin-top:1.2rem;'></div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Main map + country summary
# ─────────────────────────────────────────────────────────────────────────────

map_col, detail_col = st.columns([3, 1])

with map_col:
    st.markdown("<span class='section-header'>SPATIAL OVERVIEW</span>", unsafe_allow_html=True)

    layer_map = {
        "ACSI": ("acsi", "Agricultural Climate Stress Index", [(0, "#2ecc71"), (0.25, "#f1c40f"), (0.5, "#e67e22"), (0.75, "#c0392b"), (1.0, "#7b241c")], (0, 1)),
        "NDVI Anomaly": ("ndvi_anomaly", "NDVI Anomaly", "RdYlGn", (-0.25, 0.25)),
        "Conflict Intensity": ("conflict_intensity", "Conflict Intensity", [(0, "#1a1a2e"), (0.5, "#e67e22"), (1, "#c0392b")], (0, 1)),
        "Market Access": ("market_access_score", "Market Accessibility Score", "YlGn", (0, 1)),
    }

    if map_layer == "IPC Phase":
        fig_map = ipc_choropleth(snap_filt)
    else:
        col_key, col_title, cscale, crange = layer_map[map_layer]
        fig_map = choropleth_map(
            snap_filt,
            color_col=col_key,
            title=col_title,
            colorscale=cscale,
            range_color=crange,
        )

    st.plotly_chart(fig_map, use_container_width=True, config={"displayModeBar": False})

with detail_col:
    st.markdown("<span class='section-header'>COUNTRY SNAPSHOT</span>", unsafe_allow_html=True)
    st.markdown(f"**{focus_country}**")

    focus_snap = snapshot[snapshot["iso_a3"] == focus_iso]
    if not focus_snap.empty:
        r = focus_snap.iloc[0]
        phase = int(r["ipc_phase"])
        phase_color = IPC_COLORS[phase]
        phase_label = IPC_LABELS[phase]

        st.markdown(
            f"""
            <div style='background:{phase_color}22; border:1px solid {phase_color}66;
                        border-radius:8px; padding:12px; margin-bottom:10px;
                        text-align:center;'>
              <div style='font-size:1.5rem; font-weight:700; color:{phase_color};'>
                Phase {phase}
              </div>
              <div style='font-size:0.78rem; color:#ccc;'>{phase_label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.metric("ACSI", f"{r['acsi']:.3f}", delta=None)
        st.metric("NDVI Anomaly", f"{r['ndvi_anomaly_pct']:+.1f}%")
        st.metric("Precip Anomaly", f"{r['precip_anomaly_pct']:+.1f}%")
        st.metric("Conflict Intensity", f"{r['conflict_intensity']:.3f}")
        st.metric("Market Access", f"{r['market_access_score']:.3f}")
        st.metric("Pop. Food Insecure", f"{r['pop_food_insecure']:.1f}M")
        st.metric("WFP Access", f"{r['wfp_access_score']:.3f}")


# ─────────────────────────────────────────────────────────────────────────────
# Time-series section
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("<div style='margin-top:1rem;'></div>", unsafe_allow_html=True)
st.markdown("<span class='section-header'>VEGETATION & CLIMATE MONITORING</span>", unsafe_allow_html=True)

ts_col1, ts_col2 = st.columns(2)

with ts_col1:
    fig_ndvi = ndvi_anomaly_chart(df_filt, selected_isos[:6])
    st.plotly_chart(fig_ndvi, use_container_width=True, config={"displayModeBar": False})

with ts_col2:
    fig_precip = precipitation_chart(focus_series, focus_country)
    st.plotly_chart(fig_precip, use_container_width=True, config={"displayModeBar": False})

acsi_col1, acsi_col2 = st.columns(2)

with acsi_col1:
    fig_acsi = acsi_time_series(df_filt, selected_isos[:6])
    st.plotly_chart(fig_acsi, use_container_width=True, config={"displayModeBar": False})

with acsi_col2:
    fig_ipc = ipc_area_chart(df_filt, focus_iso)
    st.plotly_chart(fig_ipc, use_container_width=True, config={"displayModeBar": False})


# ─────────────────────────────────────────────────────────────────────────────
# ACSI breakdown + Radar
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("<span class='section-header'>STRESS INDEX COMPONENTS & VULNERABILITY PROFILE</span>", unsafe_allow_html=True)
breakdown_col, radar_col = st.columns(2)

with breakdown_col:
    if not focus_series.empty:
        comp_df = acsi_components(focus_series)
        comp_df["country"] = focus_country
        comp_df["date"] = focus_series["date"].values
        latest_date = focus_series["date"].max()
        fig_breakdown = acsi_breakdown_bar(comp_df, focus_country, latest_date)
        st.plotly_chart(fig_breakdown, use_container_width=True, config={"displayModeBar": False})

        # Table of recent ACSI values
        recent = focus_series.sort_values("date").tail(6)[
            ["date", "ndvi_anomaly", "precip_anomaly_pct",
             "soil_moisture_pctile", "et_deficit", "acsi", "ipc_phase"]
        ].copy()
        recent["date"] = recent["date"].dt.strftime("%b %Y")
        recent.columns = ["Month", "NDVI Anom.", "Precip Anom. (%)",
                          "Soil Moist. (%ile)", "ET Deficit", "ACSI", "IPC Phase"]
        st.dataframe(recent.set_index("Month"), use_container_width=True)

with radar_col:
    compare_isos = selected_isos[:5] if len(selected_isos) >= 2 else list(COUNTRIES.keys())[:5]
    fig_radar = radar_chart(snap_filt, compare_isos)
    st.plotly_chart(fig_radar, use_container_width=True, config={"displayModeBar": False})


# ─────────────────────────────────────────────────────────────────────────────
# ML Forecast section
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("<div style='margin-top:0.8rem;'></div>", unsafe_allow_html=True)
st.markdown("<span class='section-header'>MACHINE LEARNING FAMINE RISK FORECAST (6-Month Horizon)</span>", unsafe_allow_html=True)

fc_col1, fc_col2 = st.columns([1, 2])

with fc_col1:
    fc_row = latest_country_forecast(forecasts, focus_iso)
    if fc_row is not None:
        fig_fc_bar = forecast_probability_bar(fc_row, focus_country)
        st.plotly_chart(fig_fc_bar, use_container_width=True, config={"displayModeBar": False})

        pred_phase = int(fc_row.get("predicted_phase", 1))
        conf = fc_row.get("confidence", 0)
        forecast_date = fc_row.get("forecast_date")
        if pd.notna(forecast_date):
            fd_str = pd.Timestamp(forecast_date).strftime("%B %Y")
        else:
            fd_str = "N/A"
        phase_col = IPC_COLORS[pred_phase]

        if pred_phase >= 4:
            st.markdown(
                f"""<div class='alert-box'>
                ⚠️ Forecast for <b>{focus_country}</b> by <b>{fd_str}</b>:
                <span style='color:{phase_col}; font-weight:700;'>
                  {IPC_LABELS[pred_phase]}</span>
                &nbsp;({conf*100:.1f}% confidence)
                </div>""",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""<div class='info-box'>
                Forecast for <b>{focus_country}</b> by <b>{fd_str}</b>:
                <span style='color:{phase_col}; font-weight:700;'>
                  {IPC_LABELS[pred_phase]}</span>
                &nbsp;({conf*100:.1f}% confidence)
                </div>""",
                unsafe_allow_html=True,
            )
    else:
        st.info("No forecast data available for this country.")

with fc_col2:
    if not forecasts.empty:
        fig_fc_timeline = forecast_timeline(forecasts, focus_iso)
        st.plotly_chart(fig_fc_timeline, use_container_width=True, config={"displayModeBar": False})

        # All-country forecast summary table
        st.markdown("**6-Month Forecast Summary — All Countries**")
        if not forecasts.empty:
            fc_summary = (
                forecasts[forecasts["iso_a3"].isin(selected_isos)]
                .sort_values("date")
                .groupby("iso_a3")
                .last()
                .reset_index()
                .merge(snapshot[["iso_a3", "country"]], on="iso_a3", how="left")
            )
            fc_summary["Forecast Date"] = pd.to_datetime(
                fc_summary["forecast_date"]
            ).dt.strftime("%b %Y")
            fc_display = fc_summary[
                ["country", "Forecast Date", "predicted_phase", "confidence"]
                + [f"prob_phase_{i}" for i in range(1, 6)]
            ].copy()
            fc_display.columns = (
                ["Country", "Forecast Date", "Pred. Phase", "Confidence"]
                + [f"P(Ph.{i})" for i in range(1, 6)]
            )
            fc_display["Confidence"] = fc_display["Confidence"].apply(lambda x: f"{x*100:.1f}%")
            for col in [f"P(Ph.{i})" for i in range(1, 6)]:
                fc_display[col] = fc_display[col].apply(lambda x: f"{x*100:.0f}%")
            st.dataframe(fc_display.set_index("Country"), use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# Feature importance
# ─────────────────────────────────────────────────────────────────────────────

with st.expander("Model Feature Importance", expanded=False):
    if not fi_df.empty:
        fig_fi = feature_importance_chart(fi_df)
        st.plotly_chart(fig_fi, use_container_width=True, config={"displayModeBar": False})

        if model_report:
            st.markdown("**Validation Report (2024 held-out data)**")
            report_df = pd.DataFrame(model_report).T
            numeric_cols = ["precision", "recall", "f1-score", "support"]
            for col in numeric_cols:
                if col in report_df.columns:
                    if col == "support":
                        report_df[col] = report_df[col].apply(lambda x: f"{int(x)}" if pd.notna(x) else "")
                    else:
                        report_df[col] = report_df[col].apply(lambda x: f"{float(x):.3f}" if pd.notna(x) else "")
            st.dataframe(report_df, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# Spatial autocorrelation / hotspot analysis
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("<div style='margin-top:0.8rem;'></div>", unsafe_allow_html=True)
st.markdown("<span class='section-header'>SPATIAL AUTOCORRELATION & HOTSPOT ANALYSIS</span>", unsafe_allow_html=True)

hot_col1, hot_col2 = st.columns([2, 1])

with hot_col1:
    lisa_df = spatial["lisa"]
    fig_lisa = lisa_choropleth(lisa_df)
    st.plotly_chart(fig_lisa, use_container_width=True, config={"displayModeBar": False})

with hot_col2:
    gm = spatial["global_moran"]
    st.markdown("**Global Moran's I — ACSI**")

    col_a, col_b = st.columns(2)
    col_a.metric("Moran's I", f"{gm['I']:.4f}")
    col_b.metric("p-value", f"{gm['p_sim']:.4f}")

    st.info(gm["interpretation"])

    st.markdown("**LISA Cluster Summary**")
    if not lisa_df.empty:
        cluster_counts = lisa_df["cluster_label"].value_counts().reset_index()
        cluster_counts.columns = ["Cluster Type", "Countries"]
        st.dataframe(cluster_counts.set_index("Cluster Type"), use_container_width=True)

        st.markdown("**Country Cluster Assignments**")
        show_cols = ["country", "acsi", "cluster_label", "Ii", "p_sim"]
        available = [c for c in show_cols if c in lisa_df.columns]
        st.dataframe(
            lisa_df[available]
            .rename(columns={"country": "Country", "acsi": "ACSI",
                             "cluster_label": "Cluster", "p_sim": "p-value"})
            .set_index("Country"),
            use_container_width=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# WFP aid coverage section
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("<div style='margin-top:0.8rem;'></div>", unsafe_allow_html=True)
st.markdown("<span class='section-header'>WFP FOOD AID COVERAGE & RESPONSE ADEQUACY</span>", unsafe_allow_html=True)

snap_wfp = snap_filt[["country", "iso_a3", "ipc_phase", "ipc_phase_label",
                        "pop_food_insecure", "wfp_access_score", "market_access_score",
                        "conflict_intensity", "acsi"]].copy()
snap_wfp["Coverage Gap"] = (snap_wfp["ipc_phase"] >= 3) & (snap_wfp["wfp_access_score"] < 0.5)
snap_wfp["Response Adequacy"] = snap_wfp.apply(
    lambda r: "Critical Gap" if (r["ipc_phase"] >= 4 and r["wfp_access_score"] < 0.4)
    else ("Partial" if r["ipc_phase"] >= 3
    else "Adequate"),
    axis=1,
)

wfp_scatter = px.scatter(
    snap_wfp,
    x="wfp_access_score",
    y="pop_food_insecure",
    color="ipc_phase_label",
    size="acsi",
    hover_name="country",
    hover_data={"conflict_intensity": ":.3f", "market_access_score": ":.3f"},
    color_discrete_map={v: IPC_COLORS[k] for k, v in IPC_LABELS.items()},
    labels={
        "wfp_access_score": "WFP Access Score",
        "pop_food_insecure": "Food Insecure Population (M)",
        "ipc_phase_label": "IPC Phase",
    },
    title="WFP Access vs. Food Insecure Population — Bubble size = ACSI",
    size_max=40,
)
wfp_scatter.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(30,30,46,0.6)",
    font=dict(color="#e0e0e0"),
    height=340,
    margin=dict(l=10, r=10, t=40, b=10),
)
wfp_scatter.add_vline(
    x=0.5, line_dash="dot", line_color="rgba(255,165,0,0.6)",
    annotation_text="Adequacy threshold", annotation_font_color="rgba(255,165,0,0.8)",
)

wfp_c1, wfp_c2 = st.columns([2, 1])
with wfp_c1:
    st.plotly_chart(wfp_scatter, use_container_width=True, config={"displayModeBar": False})
with wfp_c2:
    st.markdown("**Response Adequacy Summary**")
    display_wfp = snap_wfp[["country", "ipc_phase", "wfp_access_score", "Response Adequacy"]].copy()
    display_wfp.columns = ["Country", "IPC Phase", "WFP Access", "Adequacy"]
    display_wfp["WFP Access"] = display_wfp["WFP Access"].apply(lambda x: f"{x:.3f}")
    st.dataframe(display_wfp.set_index("Country"), use_container_width=True)

    critical_gaps = snap_wfp[snap_wfp["Response Adequacy"] == "Critical Gap"]
    if not critical_gaps.empty:
        gap_countries = ", ".join(critical_gaps["country"])
        st.markdown(
            f"""<div class='alert-box'>
            🚨 <b>Critical WFP Coverage Gaps</b> identified in:
            <b>{gap_countries}</b>
            </div>""",
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Raw data explorer
# ─────────────────────────────────────────────────────────────────────────────

with st.expander("Raw Data Explorer", expanded=False):
    view_cols = st.multiselect(
        "Select columns",
        options=df.columns.tolist(),
        default=["country", "date", "ndvi_anomaly", "precip_anomaly_pct",
                 "acsi", "conflict_intensity", "ipc_phase", "pop_food_insecure"],
    )
    st.dataframe(
        df_filt[view_cols].sort_values(["date", "country"], ascending=[False, True]),
        use_container_width=True,
        height=340,
    )
    st.caption(
        f"Showing {len(df_filt):,} rows · "
        f"{df_filt['country'].nunique()} countries · "
        f"{df_filt['date'].nunique()} months"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    """
    <hr style='border-color:rgba(255,255,255,0.06); margin-top:2rem;'>
    <div style='text-align:center; color:#555577; font-size:0.75rem; padding-bottom:1rem;'>
      Global Food Security Early Warning System · Portfolio Project<br>
      Data sources: MODIS (NASA), CHIRPS (UCSB), ACLED, WFP VAM, IPC Global Framework<br>
      Methodology: ACSI · Random Forest Classifier · Global/Local Moran's I (PySAL)
    </div>
    """,
    unsafe_allow_html=True,
)
