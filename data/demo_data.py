"""
Synthetic data generator for the Global Food Security Early Warning System.

Produces a monthly panel dataset (2019-2025) for 10 countries in East Africa
and Yemen with realistic seasonal cycles, inter-annual variability, and
encoded crisis shocks aligned to documented events.
"""

import numpy as np
import pandas as pd

from config import (
    COUNTRIES,
    CRISIS_EVENTS,
    ACSI_WEIGHTS,
    DATA_START,
    DATA_END,
    IPC_LABELS,
)


# ─────────────────────────────────────────────────────────────────────────────
# Seasonal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _seasonal_ndvi_offset(month: int, mode: str) -> float:
    """Return the seasonal NDVI offset for a given month and rainfall regime."""
    m = month  # 1-12
    if mode == "bimodal":
        # Long rains peak ~May-June; short rains peak ~Nov-Dec
        long_rains = 0.10 * np.sin(2 * np.pi * (m - 2) / 12)
        short_rains = 0.05 * np.sin(2 * np.pi * (m - 8) / 12)
        return long_rains + short_rains
    else:  # unimodal
        # Single wet season peak ~July-August
        return 0.08 * np.sin(2 * np.pi * (m - 4) / 12)


def _seasonal_precip_factor(month: int, mode: str) -> float:
    """Multiplicative factor (positive) for monthly precipitation."""
    m = month
    if mode == "bimodal":
        long_rains = 1.0 + 0.65 * np.sin(2 * np.pi * (m - 1.5) / 12)
        short_rains = 1.0 + 0.30 * np.sin(2 * np.pi * (m - 7.5) / 12)
        factor = (long_rains + short_rains) / 2
    else:
        factor = 1.0 + 0.70 * np.sin(2 * np.pi * (m - 3.5) / 12)
    return max(factor, 0.05)


# ─────────────────────────────────────────────────────────────────────────────
# Shock application
# ─────────────────────────────────────────────────────────────────────────────

def _build_shock_series(dates: pd.DatetimeIndex) -> "dict[str, np.ndarray]":
    """Build per-country shock arrays (NDVI, precip, conflict, WFP)."""
    n = len(dates)
    shocks: dict[str, np.ndarray] = {}

    for iso in COUNTRIES:
        ndvi_shock = np.zeros(n)
        precip_shock = np.zeros(n)
        conflict_shock = np.zeros(n)
        wfp_shock = np.zeros(n)

        for event in CRISIS_EVENTS:
            e_iso, e_start, e_end, ndv, prc, con, wfp = event
            if e_iso != iso:
                continue
            start = pd.Timestamp(e_start)
            end = pd.Timestamp(e_end)
            mask = (dates >= start) & (dates <= end)

            # Apply gradual ramp-up (first 3 months) and ramp-down (last 3 months)
            idx = np.where(mask)[0]
            if len(idx) == 0:
                continue
            ramp = np.ones(len(idx))
            ramp_len = min(3, len(idx) // 3)
            if ramp_len > 0:
                ramp[:ramp_len] = np.linspace(0.3, 1.0, ramp_len)
                ramp[-ramp_len:] = np.linspace(1.0, 0.3, ramp_len)

            ndvi_shock[idx] += ndv * ramp
            precip_shock[idx] += prc * ramp
            conflict_shock[idx] += con * ramp
            wfp_shock[idx] += wfp * ramp

        shocks[iso] = np.stack(
            [ndvi_shock, precip_shock, conflict_shock, wfp_shock], axis=1
        )
    return shocks


# ─────────────────────────────────────────────────────────────────────────────
# ACSI calculation (mirrors analysis/acsi.py for use inside generator)
# ─────────────────────────────────────────────────────────────────────────────

def _compute_acsi(row: dict) -> float:
    ndvi_component = np.clip(-row["ndvi_anomaly"] / 0.3, 0, 1)
    precip_component = np.clip(-row["precip_anomaly_pct"] / 100, 0, 1)
    sm_component = 1.0 - row["soil_moisture_pctile"] / 100
    et_component = row["et_deficit"]

    acsi = (
        ACSI_WEIGHTS["ndvi"] * ndvi_component
        + ACSI_WEIGHTS["precip"] * precip_component
        + ACSI_WEIGHTS["soil_moisture"] * sm_component
        + ACSI_WEIGHTS["et_deficit"] * et_component
    )
    return float(np.clip(acsi, 0, 1))


# ─────────────────────────────────────────────────────────────────────────────
# Main generator
# ─────────────────────────────────────────────────────────────────────────────

def generate_panel(seed: int = 42) -> pd.DataFrame:
    """
    Generate the full monthly panel dataset.

    Returns
    -------
    pd.DataFrame
        Columns: country, iso_a3, date, year, month, ndvi_mean,
        ndvi_baseline, ndvi_anomaly, ndvi_anomaly_pct, precip_mm,
        precip_baseline_mm, precip_anomaly_pct, et_deficit,
        soil_moisture_pctile, conflict_events, conflict_fatalities,
        conflict_intensity, market_access_score, ag_dependency_rate,
        poverty_rate, wfp_access_score, acsi, ipc_phase, ipc_phase_label,
        pop_total, pop_food_insecure
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(DATA_START, DATA_END, freq="MS")
    shocks = _build_shock_series(dates)

    records = []

    for iso, prof in COUNTRIES.items():
        iso_shock = shocks[iso]  # shape (n_dates, 4)
        n = len(dates)

        # ── Long-term inter-annual trend (slow drift in NDVI & precip) ──────
        year_trend = np.linspace(0, -0.015, n)  # gentle drying trend

        for i, date in enumerate(dates):
            m = date.month
            ndvi_s, precip_s, conflict_s, wfp_s = iso_shock[i]

            # NDVI
            ndvi_baseline = (
                prof["ndvi_base"]
                + _seasonal_ndvi_offset(m, prof["seasonal"])
                + year_trend[i]
            )
            ndvi_noise = rng.normal(0, prof["ndvi_std"] * 0.4)
            ndvi_anomaly = ndvi_s + ndvi_noise
            ndvi_mean = float(np.clip(ndvi_baseline + ndvi_anomaly, 0.05, 0.95))
            ndvi_anomaly = ndvi_mean - ndvi_baseline
            ndvi_anomaly_pct = (ndvi_anomaly / max(ndvi_baseline, 0.01)) * 100

            # Precipitation
            precip_factor = _seasonal_precip_factor(m, prof["seasonal"])
            precip_baseline_mm = prof["precip_base"] * precip_factor
            precip_noise = rng.normal(0, prof["precip_base"] * prof["precip_cv"] * 0.5)
            precip_shock_mm = precip_s * precip_baseline_mm  # fractional shock
            precip_mm = float(
                np.clip(precip_baseline_mm + precip_shock_mm + precip_noise, 0, 500)
            )
            precip_anomaly_pct = (
                (precip_mm - precip_baseline_mm) / max(precip_baseline_mm, 1)
            ) * 100

            # Soil moisture (0-100 percentile) — correlated with precip anomaly
            sm_base = 50 + 20 * np.sin(2 * np.pi * (m - 3) / 12)
            sm_shock = precip_anomaly_pct * 0.4
            sm_noise = rng.normal(0, 8)
            soil_moisture_pctile = float(np.clip(sm_base + sm_shock + sm_noise, 1, 99))

            # ET deficit (0-1): high when precip is low & temp presumably high
            et_base = 0.3 - 0.15 * np.sin(2 * np.pi * (m - 2) / 12)
            et_deficit = float(
                np.clip(et_base - precip_anomaly_pct * 0.003 + rng.normal(0, 0.05), 0, 1)
            )

            # Conflict
            base_events = prof["conflict_base"] * 30
            conflict_events = int(
                np.clip(
                    rng.poisson(max(base_events * (1 + conflict_s) + rng.normal(0, 3), 0.1)),
                    0, 1000,
                )
            )
            base_fatalities = prof["conflict_base"] * 80
            conflict_fatalities = int(
                np.clip(
                    rng.poisson(max(base_fatalities * (1 + conflict_s) + rng.normal(0, 5), 0.1)),
                    0, 5000,
                )
            )
            conflict_intensity = float(
                np.clip(prof["conflict_base"] + conflict_s + rng.normal(0, 0.04), 0, 1)
            )

            # Market access — degrades with conflict, improves slowly
            market_access_score = float(
                np.clip(
                    prof["market_access"]
                    - 0.30 * conflict_s
                    - 0.05 * max(0, -ndvi_anomaly / 0.15)
                    + rng.normal(0, 0.03),
                    0.05,
                    0.95,
                )
            )

            # WFP access score
            wfp_access_score = float(
                np.clip(prof["wfp_access"] + wfp_s + rng.normal(0, 0.03), 0.05, 0.95)
            )

            # Poverty and ag dependency (slow change)
            poverty_rate = float(
                np.clip(
                    prof["poverty"]
                    + conflict_s * 8
                    + year_trend[i] * 30
                    + rng.normal(0, 1.5),
                    5,
                    97,
                )
            )
            ag_dependency_rate = float(
                np.clip(prof["ag_dep"] + rng.normal(0, 1.0), 10, 95)
            )

            # ACSI
            acsi_row = {
                "ndvi_anomaly": ndvi_anomaly,
                "precip_anomaly_pct": precip_anomaly_pct,
                "soil_moisture_pctile": soil_moisture_pctile,
                "et_deficit": et_deficit,
            }
            acsi = _compute_acsi(acsi_row)

            # IPC phase — derived from risk score
            risk = (
                0.35 * acsi
                + 0.30 * conflict_intensity
                + 0.20 * (poverty_rate / 100)
                + 0.15 * (1 - market_access_score)
            )
            # Base IPC phase (1-5)
            ipc_phase = int(np.clip(np.floor(1 + risk * 4.2), 1, 5))

            # Population food insecure (rough IPC3+ estimate)
            insecure_frac = {1: 0.03, 2: 0.12, 3: 0.30, 4: 0.55, 5: 0.80}[ipc_phase]
            pop_food_insecure = round(prof["pop"] * insecure_frac, 2)

            records.append(
                {
                    "country": prof["name"],
                    "iso_a3": iso,
                    "date": date,
                    "year": date.year,
                    "month": date.month,
                    "ndvi_mean": round(ndvi_mean, 4),
                    "ndvi_baseline": round(ndvi_baseline, 4),
                    "ndvi_anomaly": round(ndvi_anomaly, 4),
                    "ndvi_anomaly_pct": round(ndvi_anomaly_pct, 2),
                    "precip_mm": round(precip_mm, 1),
                    "precip_baseline_mm": round(precip_baseline_mm, 1),
                    "precip_anomaly_pct": round(precip_anomaly_pct, 1),
                    "et_deficit": round(et_deficit, 3),
                    "soil_moisture_pctile": round(soil_moisture_pctile, 1),
                    "conflict_events": conflict_events,
                    "conflict_fatalities": conflict_fatalities,
                    "conflict_intensity": round(conflict_intensity, 3),
                    "market_access_score": round(market_access_score, 3),
                    "ag_dependency_rate": round(ag_dependency_rate, 1),
                    "poverty_rate": round(poverty_rate, 1),
                    "wfp_access_score": round(wfp_access_score, 3),
                    "acsi": round(acsi, 3),
                    "ipc_phase": ipc_phase,
                    "ipc_phase_label": IPC_LABELS[ipc_phase],
                    "pop_total": prof["pop"],
                    "pop_food_insecure": pop_food_insecure,
                }
            )

    df = pd.DataFrame(records).sort_values(["date", "country"]).reset_index(drop=True)
    return df


def get_latest_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    """Return the most recent month's data for each country."""
    return df.loc[df.groupby("iso_a3")["date"].idxmax()].reset_index(drop=True)


def get_country_series(df: pd.DataFrame, iso: str) -> pd.DataFrame:
    """Return the full time series for a single country."""
    return df[df["iso_a3"] == iso].copy()
