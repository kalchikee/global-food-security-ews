"""
Spatial autocorrelation and hotspot analysis using PySAL / esda.

Computes:
  • Global Moran's I  — is there spatial clustering of ACSI values?
  • Local Moran's I (LISA) — which countries are hot-spots, cold-spots, or
    spatial outliers?
"""

import numpy as np
import pandas as pd

try:
    import libpysal.weights as lps_w
    from esda.moran import Moran, Moran_Local
    ESDA_AVAILABLE = True
except ImportError:
    ESDA_AVAILABLE = False

from config import NEIGHBORS


# ─────────────────────────────────────────────────────────────────────────────
# Spatial weights
# ─────────────────────────────────────────────────────────────────────────────

def build_weights(iso_list: list[str]) -> "lps_w.W | None":
    """
    Build a row-standardised queen-contiguity weights matrix from
    the manually defined NEIGHBORS dictionary in config.py.

    Parameters
    ----------
    iso_list : ordered list of ISO-3 codes (defines the index ordering)

    Returns
    -------
    libpysal.weights.W or None if esda is unavailable
    """
    if not ESDA_AVAILABLE:
        return None

    idx = {iso: i for i, iso in enumerate(iso_list)}
    neighbors_int = {}
    for iso in iso_list:
        nbrs = [idx[n] for n in NEIGHBORS.get(iso, []) if n in idx]
        neighbors_int[idx[iso]] = nbrs

    W = lps_w.W(neighbors_int)
    W.transform = "r"  # row-standardise
    return W


# ─────────────────────────────────────────────────────────────────────────────
# Global Moran's I
# ─────────────────────────────────────────────────────────────────────────────

def global_morans_i(
    values: np.ndarray,
    W: "lps_w.W",
    permutations: int = 999,
) -> dict:
    """
    Compute Global Moran's I.

    Parameters
    ----------
    values : array of length n, ordered to match W
    W      : spatial weights object

    Returns
    -------
    dict with keys: I, p_sim, EI, z_sim, interpretation
    """
    if not ESDA_AVAILABLE or W is None:
        return {"I": np.nan, "p_sim": np.nan, "EI": np.nan, "z_sim": np.nan,
                "interpretation": "esda not available"}

    mi = Moran(values, W, permutations=permutations)

    if mi.p_sim < 0.05:
        if mi.I > 0:
            interp = "Significant positive clustering (similar values grouped)"
        else:
            interp = "Significant negative clustering (dispersion pattern)"
    else:
        interp = "No significant spatial autocorrelation detected"

    return {
        "I": round(float(mi.I), 4),
        "EI": round(float(mi.EI), 4),
        "z_sim": round(float(mi.z_sim), 4),
        "p_sim": round(float(mi.p_sim), 4),
        "interpretation": interp,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Local Moran's I (LISA)
# ─────────────────────────────────────────────────────────────────────────────

LISA_QUAD_LABELS = {
    1: "High-High (Hot Spot)",
    2: "Low-Low (Cold Spot)",
    3: "Low-High (Spatial Outlier)",
    4: "High-Low (Spatial Outlier)",
    0: "Not Significant",
}

LISA_COLORS = {
    "High-High (Hot Spot)": "#C80000",
    "Low-Low (Cold Spot)": "#6baed6",
    "Low-High (Spatial Outlier)": "#fd8d3c",
    "High-Low (Spatial Outlier)": "#fec44f",
    "Not Significant": "#cccccc",
}


def local_morans_i(
    iso_list: list[str],
    values: np.ndarray,
    W: "lps_w.W",
    permutations: int = 999,
    significance: float = 0.05,
) -> pd.DataFrame:
    """
    Compute Local Moran's I (LISA) for each country.

    Returns
    -------
    pd.DataFrame with columns: iso_a3, Ii, p_sim, quadrant, cluster_label, color
    """
    if not ESDA_AVAILABLE or W is None:
        return pd.DataFrame(
            {"iso_a3": iso_list, "cluster_label": ["esda not available"] * len(iso_list)}
        )

    lm = Moran_Local(values, W, permutations=permutations)

    quads = lm.q.copy().astype(int)
    # Zero out non-significant locations
    not_sig = lm.p_sim >= significance
    quads[not_sig] = 0

    labels = [LISA_QUAD_LABELS[q] for q in quads]
    colors = [LISA_COLORS[l] for l in labels]

    return pd.DataFrame(
        {
            "iso_a3": iso_list,
            "Ii": np.round(lm.Is, 4),
            "p_sim": np.round(lm.p_sim, 4),
            "quadrant": quads,
            "cluster_label": labels,
            "color": colors,
        }
    )


# ─────────────────────────────────────────────────────────────────────────────
# Convenience wrapper
# ─────────────────────────────────────────────────────────────────────────────

def run_spatial_analysis(
    snapshot: pd.DataFrame, variable: str = "acsi"
) -> dict:
    """
    Run full spatial analysis on a country snapshot.

    Parameters
    ----------
    snapshot : DataFrame with one row per country (latest month)
    variable : column to analyse (default 'acsi')

    Returns
    -------
    dict with keys:
        global_moran  – result dict from global_morans_i
        lisa          – DataFrame from local_morans_i
        iso_order     – ordered list of ISO codes
        values        – numpy array of values in iso_order
    """
    snap = snapshot.dropna(subset=[variable]).copy()
    iso_list = snap["iso_a3"].tolist()
    values = snap[variable].values.astype(float)

    W = build_weights(iso_list)
    global_mi = global_morans_i(values, W)
    lisa_df = local_morans_i(iso_list, values, W)

    # Merge cluster labels back onto snapshot
    lisa_df = lisa_df.merge(snap[["iso_a3", "country", variable]], on="iso_a3", how="left")

    return {
        "global_moran": global_mi,
        "lisa": lisa_df,
        "iso_order": iso_list,
        "values": values,
    }
