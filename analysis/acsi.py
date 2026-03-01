"""
Agricultural Climate Stress Index (ACSI) computation.

ACSI aggregates four normalized stress components into a single 0–1 index:
  • NDVI anomaly   (weight 0.35)
  • Precipitation deficit (weight 0.30)
  • Soil-moisture deficit (weight 0.20)
  • Evapotranspiration deficit (weight 0.15)

Values close to 1 indicate severe agricultural stress; values near 0 indicate
favorable conditions.
"""

import pandas as pd
import numpy as np

from config import ACSI_WEIGHTS


def compute_acsi(df: pd.DataFrame) -> pd.Series:
    """
    Compute ACSI for every row in *df*.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns: ndvi_anomaly, precip_anomaly_pct,
        soil_moisture_pctile, et_deficit.

    Returns
    -------
    pd.Series of float (0–1)
    """
    # Normalised NDVI stress: negative anomaly → stress (clipped 0-1)
    ndvi_comp = np.clip(-df["ndvi_anomaly"] / 0.30, 0, 1)

    # Normalised precipitation deficit
    precip_comp = np.clip(-df["precip_anomaly_pct"] / 100.0, 0, 1)

    # Soil-moisture deficit (low percentile = high deficit)
    sm_comp = 1.0 - df["soil_moisture_pctile"] / 100.0

    # ET deficit already scaled 0-1
    et_comp = df["et_deficit"].clip(0, 1)

    acsi = (
        ACSI_WEIGHTS["ndvi"] * ndvi_comp
        + ACSI_WEIGHTS["precip"] * precip_comp
        + ACSI_WEIGHTS["soil_moisture"] * sm_comp
        + ACSI_WEIGHTS["et_deficit"] * et_comp
    )
    return acsi.clip(0, 1).rename("acsi")


def acsi_components(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a DataFrame of the four weighted ACSI components (for visualisation).

    Columns: ndvi_comp, precip_comp, sm_comp, et_comp (all 0–1, weighted).
    """
    out = pd.DataFrame(
        {
            "NDVI Anomaly": (ACSI_WEIGHTS["ndvi"] * np.clip(-df["ndvi_anomaly"] / 0.30, 0, 1)),
            "Precip Deficit": (ACSI_WEIGHTS["precip"] * np.clip(-df["precip_anomaly_pct"] / 100.0, 0, 1)),
            "Soil Moisture Deficit": (ACSI_WEIGHTS["soil_moisture"] * (1.0 - df["soil_moisture_pctile"] / 100.0)),
            "ET Deficit": (ACSI_WEIGHTS["et_deficit"] * df["et_deficit"].clip(0, 1)),
        },
        index=df.index,
    )
    return out


def rolling_acsi(df: pd.DataFrame, window: int = 3) -> pd.DataFrame:
    """
    Compute a rolling-average ACSI per country for smoothed trend analysis.

    Parameters
    ----------
    df   : panel DataFrame (must contain iso_a3, date, and ACSI inputs)
    window : number of months for the rolling window

    Returns
    -------
    df with an additional 'acsi_rolling' column
    """
    df = df.copy().sort_values(["iso_a3", "date"])
    df["acsi_rolling"] = (
        df.groupby("iso_a3")["acsi"]
        .transform(lambda s: s.rolling(window, min_periods=1).mean())
    )
    return df
