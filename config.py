"""
Configuration: country profiles, IPC classifications, color schemes, and constants.
"""

# ── Country profiles ──────────────────────────────────────────────────────────
# Keys: ISO 3-letter code
# Values: base NDVI, NDVI std-dev, monthly precip baseline (mm),
#         precip coefficient of variation, baseline conflict intensity (0-1),
#         market access score (0-1), agricultural dependency (%),
#         household poverty rate (%), total population (M),
#         rainfall seasonality ('bimodal' | 'unimodal')

COUNTRIES = {
    "ETH": {
        "name": "Ethiopia",
        "ndvi_base": 0.42,
        "ndvi_std": 0.08,
        "precip_base": 65,
        "precip_cv": 0.25,
        "conflict_base": 0.28,
        "market_access": 0.45,
        "ag_dep": 72,
        "poverty": 65,
        "pop": 120.3,
        "seasonal": "bimodal",
        "wfp_access": 0.50,
    },
    "KEN": {
        "name": "Kenya",
        "ndvi_base": 0.45,
        "ndvi_std": 0.07,
        "precip_base": 70,
        "precip_cv": 0.22,
        "conflict_base": 0.18,
        "market_access": 0.55,
        "ag_dep": 61,
        "poverty": 36,
        "pop": 56.4,
        "seasonal": "bimodal",
        "wfp_access": 0.62,
    },
    "SOM": {
        "name": "Somalia",
        "ndvi_base": 0.28,
        "ndvi_std": 0.06,
        "precip_base": 28,
        "precip_cv": 0.40,
        "conflict_base": 0.65,
        "market_access": 0.22,
        "ag_dep": 80,
        "poverty": 73,
        "pop": 18.1,
        "seasonal": "bimodal",
        "wfp_access": 0.38,
    },
    "SDN": {
        "name": "Sudan",
        "ndvi_base": 0.35,
        "ndvi_std": 0.07,
        "precip_base": 45,
        "precip_cv": 0.30,
        "conflict_base": 0.35,
        "market_access": 0.38,
        "ag_dep": 65,
        "poverty": 55,
        "pop": 46.3,
        "seasonal": "unimodal",
        "wfp_access": 0.44,
    },
    "SSD": {
        "name": "South Sudan",
        "ndvi_base": 0.40,
        "ndvi_std": 0.08,
        "precip_base": 68,
        "precip_cv": 0.28,
        "conflict_base": 0.60,
        "market_access": 0.18,
        "ag_dep": 80,
        "poverty": 82,
        "pop": 11.4,
        "seasonal": "unimodal",
        "wfp_access": 0.30,
    },
    "UGA": {
        "name": "Uganda",
        "ndvi_base": 0.52,
        "ndvi_std": 0.05,
        "precip_base": 102,
        "precip_cv": 0.18,
        "conflict_base": 0.15,
        "market_access": 0.52,
        "ag_dep": 72,
        "poverty": 41,
        "pop": 48.6,
        "seasonal": "bimodal",
        "wfp_access": 0.60,
    },
    "TZA": {
        "name": "Tanzania",
        "ndvi_base": 0.48,
        "ndvi_std": 0.06,
        "precip_base": 82,
        "precip_cv": 0.20,
        "conflict_base": 0.10,
        "market_access": 0.48,
        "ag_dep": 66,
        "poverty": 49,
        "pop": 65.5,
        "seasonal": "bimodal",
        "wfp_access": 0.55,
    },
    "ERI": {
        "name": "Eritrea",
        "ndvi_base": 0.22,
        "ndvi_std": 0.05,
        "precip_base": 20,
        "precip_cv": 0.45,
        "conflict_base": 0.25,
        "market_access": 0.30,
        "ag_dep": 70,
        "poverty": 69,
        "pop": 3.5,
        "seasonal": "unimodal",
        "wfp_access": 0.35,
    },
    "DJI": {
        "name": "Djibouti",
        "ndvi_base": 0.14,
        "ndvi_std": 0.03,
        "precip_base": 14,
        "precip_cv": 0.50,
        "conflict_base": 0.10,
        "market_access": 0.42,
        "ag_dep": 30,
        "poverty": 21,
        "pop": 1.1,
        "seasonal": "bimodal",
        "wfp_access": 0.70,
    },
    "YEM": {
        "name": "Yemen",
        "ndvi_base": 0.24,
        "ndvi_std": 0.05,
        "precip_base": 24,
        "precip_cv": 0.38,
        "conflict_base": 0.55,
        "market_access": 0.28,
        "ag_dep": 55,
        "poverty": 78,
        "pop": 33.7,
        "seasonal": "unimodal",
        "wfp_access": 0.40,
    },
}

# ── Neighbors (queen contiguity) for spatial autocorrelation ─────────────────
NEIGHBORS = {
    "ETH": ["KEN", "SOM", "SDN", "ERI", "SSD", "DJI"],
    "KEN": ["ETH", "SOM", "TZA", "UGA", "SSD"],
    "SOM": ["ETH", "KEN", "DJI"],
    "SDN": ["ETH", "ERI", "SSD"],
    "SSD": ["ETH", "KEN", "UGA", "SDN"],
    "UGA": ["KEN", "TZA", "SSD"],
    "TZA": ["KEN", "UGA"],
    "ERI": ["ETH", "SDN", "DJI"],
    "DJI": ["ETH", "SOM", "ERI"],
    "YEM": ["DJI"],  # maritime proximity
}

# ── Crisis shock events ────────────────────────────────────────────────────────
# Each entry: (iso_a3, start YYYY-MM, end YYYY-MM,
#              NDVI shock, precip shock, conflict shock, wfp degradation)
CRISIS_EVENTS = [
    # 2022 Horn of Africa mega-drought
    ("SOM", "2021-06", "2023-06", -0.12, -0.42, +0.18, -0.15),
    ("ETH", "2021-06", "2023-03", -0.09, -0.36, +0.22, -0.12),
    ("KEN", "2021-06", "2023-03", -0.07, -0.30, +0.05, -0.08),
    ("ERI", "2021-06", "2022-12", -0.06, -0.25, +0.08, -0.10),
    # 2023–2025 Sudan civil war
    ("SDN", "2023-04", "2025-12", -0.05, -0.08, +0.42, -0.20),
    # South Sudan persistent conflict
    ("SSD", "2019-01", "2025-12", -0.02, +0.00, +0.18, -0.12),
    # Yemen humanitarian crisis
    ("YEM", "2019-01", "2025-12", -0.04, -0.10, +0.20, -0.18),
    # 2020 locust invasion (East Africa)
    ("ETH", "2020-01", "2020-08", -0.07, +0.00, +0.05, -0.05),
    ("KEN", "2020-01", "2020-08", -0.06, +0.00, +0.03, -0.04),
    ("SOM", "2020-01", "2020-08", -0.05, +0.00, +0.03, -0.03),
]

# ── IPC color scheme ──────────────────────────────────────────────────────────
IPC_COLORS = {
    1: "#CDFACD",
    2: "#FAE61E",
    3: "#E67800",
    4: "#C80000",
    5: "#640000",
}

IPC_LABELS = {
    1: "Phase 1 – Minimal",
    2: "Phase 2 – Stressed",
    3: "Phase 3 – Crisis",
    4: "Phase 4 – Emergency",
    5: "Phase 5 – Famine",
}

IPC_TEXT_COLORS = {1: "#333", 2: "#333", 3: "#fff", 4: "#fff", 5: "#fff"}

# ── ACSI component weights ────────────────────────────────────────────────────
ACSI_WEIGHTS = {
    "ndvi": 0.35,
    "precip": 0.30,
    "soil_moisture": 0.20,
    "et_deficit": 0.15,
}

# ── Date range ────────────────────────────────────────────────────────────────
DATA_START = "2019-01-01"
DATA_END = "2025-12-01"

# ── Dashboard palette ─────────────────────────────────────────────────────────
PALETTE = {
    "primary": "#1a6b3a",
    "secondary": "#2ecc71",
    "danger": "#c0392b",
    "warning": "#f39c12",
    "bg": "#0f1117",
    "card": "#1e1e2e",
    "text": "#e0e0e0",
}

ACSI_COLORSCALE = [
    [0.0, "#2ecc71"],
    [0.25, "#f1c40f"],
    [0.5, "#e67e22"],
    [0.75, "#c0392b"],
    [1.0, "#7b241c"],
]
