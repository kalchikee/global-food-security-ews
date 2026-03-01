"""
Reusable Plotly chart helpers for the Global Food Security dashboard.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from config import IPC_COLORS, IPC_LABELS, ACSI_COLORSCALE, PALETTE


# ── Shared layout defaults ────────────────────────────────────────────────────

_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(30,30,46,0.6)",
    font=dict(family="Inter, sans-serif", color="#e0e0e0", size=12),
    margin=dict(l=10, r=10, t=40, b=10),
    legend=dict(bgcolor="rgba(0,0,0,0)", font_size=11),
)

_AXIS = dict(
    gridcolor="rgba(255,255,255,0.08)",
    zerolinecolor="rgba(255,255,255,0.15)",
    tickfont_color="#b0b0c0",
)


# ─────────────────────────────────────────────────────────────────────────────
# Choropleth map
# ─────────────────────────────────────────────────────────────────────────────

def choropleth_map(
    snapshot: pd.DataFrame,
    color_col: str = "acsi",
    title: str = "Agricultural Climate Stress Index",
    colorscale: list | str = ACSI_COLORSCALE,
    range_color: tuple = (0, 1),
    hover_cols: list[str] | None = None,
) -> go.Figure:
    """
    Plotly choropleth of the latest snapshot coloured by *color_col*.
    Uses ISO-3 location codes — no shapefile required.
    """
    if hover_cols is None:
        hover_cols = ["ipc_phase_label", "acsi", "ndvi_anomaly_pct",
                      "precip_anomaly_pct", "conflict_intensity",
                      "pop_food_insecure"]

    fig = px.choropleth(
        snapshot,
        locations="iso_a3",
        color=color_col,
        hover_name="country",
        hover_data={c: True for c in hover_cols if c in snapshot.columns},
        color_continuous_scale=colorscale,
        range_color=range_color,
        locationmode="ISO-3",
        title=title,
    )
    fig.update_geos(
        showcoastlines=True,
        coastlinecolor="rgba(255,255,255,0.3)",
        showland=True,
        landcolor="#1a1a2e",
        showocean=True,
        oceancolor="#0d1b2a",
        showcountries=True,
        countrycolor="rgba(255,255,255,0.2)",
        fitbounds="locations",
        visible=True,
        bgcolor="rgba(0,0,0,0)",
    )
    fig.update_coloraxes(
        colorbar=dict(
            title=dict(text=color_col.upper(), font_color="#e0e0e0"),
            tickfont_color="#e0e0e0",
            bgcolor="rgba(0,0,0,0)",
            outlinewidth=0,
            len=0.7,
        )
    )
    fig.update_layout(
        **_LAYOUT,
        title_font_size=14,
        title_font_color="#e0e0e0",
        geo_bgcolor="rgba(0,0,0,0)",
        height=460,
    )
    return fig


def ipc_choropleth(snapshot: pd.DataFrame) -> go.Figure:
    """IPC-phase choropleth using the official IPC colour palette."""
    color_discrete_map = {v: IPC_COLORS[k] for k, v in IPC_LABELS.items()}

    # Ensure categorical ordering
    snapshot = snapshot.copy()
    snapshot["ipc_phase_label"] = pd.Categorical(
        snapshot["ipc_phase_label"],
        categories=list(IPC_LABELS.values()),
        ordered=True,
    )

    fig = px.choropleth(
        snapshot.sort_values("ipc_phase"),
        locations="iso_a3",
        color="ipc_phase_label",
        hover_name="country",
        hover_data={
            "ipc_phase": True,
            "acsi": ":.3f",
            "conflict_intensity": ":.3f",
            "pop_food_insecure": ":.1f",
        },
        color_discrete_map=color_discrete_map,
        category_orders={"ipc_phase_label": list(IPC_LABELS.values())},
        locationmode="ISO-3",
        title="IPC Food Security Phase Classification",
    )
    fig.update_geos(
        showcoastlines=True,
        coastlinecolor="rgba(255,255,255,0.3)",
        showland=True,
        landcolor="#1a1a2e",
        showocean=True,
        oceancolor="#0d1b2a",
        showcountries=True,
        countrycolor="rgba(255,255,255,0.2)",
        fitbounds="locations",
        visible=True,
    )
    fig.update_layout(
        **_LAYOUT,
        height=460,
        title_font_size=14,
        title_font_color="#e0e0e0",
        legend_title_text="IPC Phase",
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Time-series charts
# ─────────────────────────────────────────────────────────────────────────────

def ndvi_anomaly_chart(df: pd.DataFrame, countries: list[str]) -> go.Figure:
    """
    Multi-country NDVI anomaly time series with a zero reference line and
    shaded drought periods.
    """
    fig = go.Figure()
    colours = px.colors.qualitative.Set2

    for i, iso in enumerate(countries):
        sub = df[df["iso_a3"] == iso].sort_values("date")
        col = colours[i % len(colours)]
        country_name = sub["country"].iloc[0] if not sub.empty else iso

        fig.add_trace(
            go.Scatter(
                x=sub["date"],
                y=sub["ndvi_anomaly"],
                mode="lines",
                name=country_name,
                line=dict(color=col, width=2),
                hovertemplate=(
                    "<b>%{fullData.name}</b><br>%{x|%b %Y}<br>"
                    "NDVI Anomaly: %{y:.3f}<extra></extra>"
                ),
            )
        )

    fig.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.4)", line_width=1)

    # Drought band annotation
    fig.add_hrect(
        y0=-0.5, y1=-0.05,
        fillcolor="rgba(200,0,0,0.06)",
        layer="below", line_width=0,
    )

    fig.update_layout(
        **_LAYOUT,
        title="NDVI Anomaly — Deviation from Long-term Baseline",
        title_font_size=13,
        height=320,
        xaxis=dict(title="", **_AXIS),
        yaxis=dict(title="NDVI Anomaly", **_AXIS),
    )
    return fig


def precipitation_chart(series: pd.DataFrame, country: str) -> go.Figure:
    """Bar chart of monthly precipitation vs. baseline for a single country."""
    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=series["date"],
            y=series["precip_mm"],
            name="Actual (mm)",
            marker_color=[
                "#e74c3c" if v < b else "#2ecc71"
                for v, b in zip(series["precip_mm"], series["precip_baseline_mm"])
            ],
            opacity=0.85,
            hovertemplate="%{x|%b %Y}<br>Precip: %{y:.1f} mm<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=series["date"],
            y=series["precip_baseline_mm"],
            mode="lines",
            name="Baseline",
            line=dict(color="rgba(255,255,100,0.7)", width=1.5, dash="dash"),
        )
    )

    fig.update_layout(
        **_LAYOUT,
        title=f"Monthly Precipitation vs. Baseline — {country}",
        title_font_size=13,
        height=300,
        xaxis=dict(**_AXIS),
        yaxis=dict(title="mm", **_AXIS),
        barmode="overlay",
    )
    return fig


def acsi_time_series(df: pd.DataFrame, countries: list[str]) -> go.Figure:
    """ACSI trend lines for selected countries."""
    fig = go.Figure()
    colours = px.colors.qualitative.Pastel

    for i, iso in enumerate(countries):
        sub = df[df["iso_a3"] == iso].sort_values("date")
        col = colours[i % len(colours)]
        name = sub["country"].iloc[0] if not sub.empty else iso

        fig.add_trace(
            go.Scatter(
                x=sub["date"],
                y=sub["acsi"],
                mode="lines",
                name=name,
                line=dict(color=col, width=2),
                fill="tozeroy",
                fillcolor=col.replace("rgb", "rgba").replace(")", ",0.08)"),
            )
        )

    fig.add_hline(
        y=0.55, line_dash="dot", line_color="rgba(255,165,0,0.6)",
        annotation_text="Crisis threshold (0.55)", annotation_position="top right",
        annotation_font_color="rgba(255,165,0,0.8)",
    )

    fig.update_layout(
        **_LAYOUT,
        title="Agricultural Climate Stress Index (ACSI) Over Time",
        title_font_size=13,
        height=300,
        xaxis=dict(**_AXIS),
        yaxis=dict(title="ACSI (0 = no stress, 1 = extreme)", range=[0, 1], **_AXIS),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# IPC phase charts
# ─────────────────────────────────────────────────────────────────────────────

def ipc_area_chart(df: pd.DataFrame, iso: str) -> go.Figure:
    """
    Stacked area chart showing the fraction of time spent at each IPC phase
    (based on a rolling 3-month window) for a single country.
    """
    sub = df[df["iso_a3"] == iso].sort_values("date").copy()

    # One-hot encode the IPC phase
    for phase in range(1, 6):
        sub[f"phase_{phase}"] = (sub["ipc_phase"] == phase).astype(int)

    fig = go.Figure()
    for phase in range(5, 0, -1):
        col = IPC_COLORS[phase]
        fig.add_trace(
            go.Scatter(
                x=sub["date"],
                y=sub[f"phase_{phase}"],
                mode="lines",
                name=IPC_LABELS[phase],
                stackgroup="one",
                line=dict(width=0),
                fillcolor=col,
                hovertemplate=f"{IPC_LABELS[phase]}<br>%{{x|%b %Y}}<extra></extra>",
            )
        )

    fig.update_layout(
        **_LAYOUT,
        title=f"IPC Phase Timeline — {sub['country'].iloc[0]}",
        title_font_size=13,
        height=280,
        xaxis=dict(**_AXIS),
        yaxis=dict(title="IPC Phase Active", range=[0, 1.05], **_AXIS),
        showlegend=True,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Forecast charts
# ─────────────────────────────────────────────────────────────────────────────

def forecast_probability_bar(forecast_row: pd.Series, country: str) -> go.Figure:
    """
    Horizontal bar chart showing the probability distribution over IPC phases
    for a single country's 6-month forecast.
    """
    phases = list(range(1, 6))
    probs = [forecast_row.get(f"prob_phase_{p}", 0) for p in phases]
    labels = [IPC_LABELS[p] for p in phases]
    colours = [IPC_COLORS[p] for p in phases]

    fig = go.Figure(
        go.Bar(
            y=labels,
            x=probs,
            orientation="h",
            marker_color=colours,
            text=[f"{p*100:.1f}%" for p in probs],
            textposition="auto",
            textfont_color="#e0e0e0",
        )
    )
    pred_phase = int(forecast_row.get("predicted_phase", 1))
    conf = forecast_row.get("confidence", 0)
    fig.update_layout(
        **_LAYOUT,
        title=(
            f"6-Month Famine Risk Forecast — {country}<br>"
            f"<sup>Predicted Phase {pred_phase} with {conf*100:.1f}% confidence</sup>"
        ),
        title_font_size=13,
        height=300,
        xaxis=dict(title="Probability", tickformat=".0%", range=[0, 1], **_AXIS),
        yaxis=dict(**_AXIS),
    )
    return fig


def forecast_timeline(forecasts: pd.DataFrame, iso: str) -> go.Figure:
    """Line chart showing the predicted IPC phase over the forecast horizon."""
    sub = forecasts[forecasts["iso_a3"] == iso].sort_values("forecast_date")
    if sub.empty:
        return go.Figure()

    country = sub["country"].iloc[0]
    fig = go.Figure()

    # Actual IPC (from feature df date)
    fig.add_trace(
        go.Scatter(
            x=sub["date"],
            y=sub["ipc_phase"],
            mode="lines+markers",
            name="Actual IPC",
            line=dict(color="#2ecc71", width=2),
        )
    )
    # Predicted IPC phase
    fig.add_trace(
        go.Scatter(
            x=sub["forecast_date"],
            y=sub["predicted_phase"],
            mode="lines+markers",
            name="Predicted IPC (6m ahead)",
            line=dict(color="#e74c3c", width=2, dash="dash"),
        )
    )

    fig.update_layout(
        **_LAYOUT,
        title=f"IPC Phase Forecast Timeline — {country}",
        title_font_size=13,
        height=300,
        xaxis=dict(**_AXIS),
        yaxis=dict(title="IPC Phase", tickvals=list(range(1, 6)),
                   ticktext=[IPC_LABELS[i] for i in range(1, 6)], **_AXIS),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# ACSI component breakdown
# ─────────────────────────────────────────────────────────────────────────────

def acsi_breakdown_bar(components: pd.DataFrame, country: str, date: pd.Timestamp) -> go.Figure:
    """
    Horizontal stacked bar showing the contribution of each ACSI component
    for a single country-month.
    """
    row = components.loc[
        (components.get("country") == country) & (components.get("date") == date)
    ]
    if row.empty and not components.empty:
        row = components.iloc[[-1]]

    comp_cols = ["NDVI Anomaly", "Precip Deficit", "Soil Moisture Deficit", "ET Deficit"]
    comp_colors = ["#e74c3c", "#f39c12", "#8e44ad", "#3498db"]

    values = []
    for col in comp_cols:
        if col in components.columns:
            val = float(row[col].values[0]) if not row.empty else 0
        else:
            val = 0
        values.append(max(val, 0))

    fig = go.Figure()
    for label, val, color in zip(comp_cols, values, comp_colors):
        fig.add_trace(
            go.Bar(
                name=label,
                x=[val],
                y=["ACSI"],
                orientation="h",
                marker_color=color,
                text=f"{val:.3f}",
                textposition="inside",
                textfont_color="white",
            )
        )

    fig.update_layout(
        **_LAYOUT,
        barmode="stack",
        title=f"ACSI Component Breakdown — {country}",
        title_font_size=13,
        height=180,
        xaxis=dict(title="Weighted Contribution", range=[0, 1], **_AXIS),
        yaxis=dict(**_AXIS),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Hotspot / LISA map
# ─────────────────────────────────────────────────────────────────────────────

def lisa_choropleth(lisa_df: pd.DataFrame, variable: str = "acsi") -> go.Figure:
    """
    Choropleth coloured by LISA cluster type (Hot-spot, Cold-spot, Outlier,
    Not Significant).
    """
    color_map = {
        "High-High (Hot Spot)": "#C80000",
        "Low-Low (Cold Spot)": "#6baed6",
        "Low-High (Spatial Outlier)": "#fd8d3c",
        "High-Low (Spatial Outlier)": "#fec44f",
        "Not Significant": "#555577",
    }

    fig = px.choropleth(
        lisa_df,
        locations="iso_a3",
        color="cluster_label",
        hover_name="country",
        hover_data={variable: ":.3f", "Ii": ":.4f", "p_sim": ":.4f"},
        color_discrete_map=color_map,
        locationmode="ISO-3",
        title="LISA Cluster Map — Spatial Autocorrelation of ACSI",
    )
    fig.update_geos(
        showcoastlines=True,
        coastlinecolor="rgba(255,255,255,0.3)",
        showland=True,
        landcolor="#1a1a2e",
        showocean=True,
        oceancolor="#0d1b2a",
        showcountries=True,
        countrycolor="rgba(255,255,255,0.2)",
        fitbounds="locations",
    )
    fig.update_layout(
        **_LAYOUT,
        height=400,
        title_font_size=13,
        title_font_color="#e0e0e0",
        legend_title_text="Cluster Type",
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Feature importance
# ─────────────────────────────────────────────────────────────────────────────

def feature_importance_chart(fi_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of top-20 model feature importances."""
    top = fi_df.head(20).sort_values("importance")
    fig = go.Figure(
        go.Bar(
            y=top["feature"],
            x=top["importance"],
            orientation="h",
            marker_color="#2ecc71",
        )
    )
    fig.update_layout(
        **_LAYOUT,
        title="Random Forest — Feature Importance (Top 20)",
        title_font_size=13,
        height=380,
        xaxis=dict(title="Mean Decrease in Impurity", **_AXIS),
        yaxis=dict(**_AXIS),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Country radar chart
# ─────────────────────────────────────────────────────────────────────────────

def radar_chart(snapshot: pd.DataFrame, isos: list[str]) -> go.Figure:
    """
    Radar chart comparing countries on key vulnerability dimensions.
    """
    dims = {
        "ACSI": "acsi",
        "Conflict": "conflict_intensity",
        "Poverty": "poverty_rate",
        "Ag. Dep.": "ag_dependency_rate",
        "Mkt Barrier": "market_access_score",  # will be inverted
        "Soil Deficit": "soil_moisture_pctile",  # will be inverted
    }

    fig = go.Figure()
    colours = px.colors.qualitative.Bold

    for i, iso in enumerate(isos):
        row = snapshot[snapshot["iso_a3"] == iso]
        if row.empty:
            continue
        row = row.iloc[0]

        values = []
        for label, col in dims.items():
            v = float(row.get(col, 0))
            # Normalise all to 0-1
            if col == "poverty_rate":
                v = v / 100
            elif col == "ag_dependency_rate":
                v = v / 100
            elif col == "market_access_score":
                v = 1 - v  # invert: low access = high barrier
            elif col == "soil_moisture_pctile":
                v = 1 - v / 100  # invert: low moisture = high deficit
            values.append(round(v, 3))

        # Close the radar
        values.append(values[0])
        labels = list(dims.keys()) + [list(dims.keys())[0]]

        fig.add_trace(
            go.Scatterpolar(
                r=values,
                theta=labels,
                fill="toself",
                name=row["country"],
                line_color=colours[i % len(colours)],
                fillcolor=colours[i % len(colours)].replace("rgb", "rgba").replace(")", ",0.10)"),
                opacity=0.85,
            )
        )

    fig.update_layout(
        **_LAYOUT,
        polar=dict(
            bgcolor="rgba(30,30,46,0.6)",
            radialaxis=dict(visible=True, range=[0, 1], tickfont_color="#b0b0c0",
                            gridcolor="rgba(255,255,255,0.1)"),
            angularaxis=dict(tickfont_color="#d0d0e0", gridcolor="rgba(255,255,255,0.1)"),
        ),
        title="Country Vulnerability Profile Comparison",
        title_font_size=13,
        height=400,
    )
    return fig
