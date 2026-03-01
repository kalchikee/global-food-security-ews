"""
ML-based famine risk forecasting.

Pipeline
--------
1. Build feature matrix from historical panel data (lags + rolling stats).
2. Target: IPC phase 6 months ahead.
3. Train a Random Forest classifier on the training window.
4. Generate 6-month-ahead probability distributions for every country-month.
5. Expose a convenience function that returns a tidy forecast DataFrame.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import classification_report


# ─────────────────────────────────────────────────────────────────────────────
# Feature engineering
# ─────────────────────────────────────────────────────────────────────────────

LAG_COLS = ["acsi", "ndvi_anomaly", "precip_anomaly_pct", "conflict_intensity"]
STATIC_COLS = ["market_access_score", "ag_dependency_rate", "poverty_rate", "wfp_access_score"]
N_LAGS = 3
FORECAST_HORIZON = 6  # months ahead


def _build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create lagged features and rolling statistics for each country time series.
    """
    df = df.copy().sort_values(["iso_a3", "date"])
    feat_frames = []

    for iso, grp in df.groupby("iso_a3"):
        grp = grp.sort_values("date").copy()

        # Lag features
        for col in LAG_COLS:
            for lag in range(1, N_LAGS + 1):
                grp[f"{col}_lag{lag}"] = grp[col].shift(lag)

        # 3-month rolling mean
        for col in LAG_COLS:
            grp[f"{col}_roll3"] = grp[col].rolling(3, min_periods=1).mean()

        # Seasonality
        grp["month_sin"] = np.sin(2 * np.pi * grp["month"] / 12)
        grp["month_cos"] = np.cos(2 * np.pi * grp["month"] / 12)

        # Future IPC target (6 months ahead)
        grp["ipc_future"] = grp["ipc_phase"].shift(-FORECAST_HORIZON)

        feat_frames.append(grp)

    return pd.concat(feat_frames).reset_index(drop=True)


def _feature_cols(df: pd.DataFrame) -> "list[str]":
    """Return the list of feature column names used for modelling."""
    lag_feat = [
        f"{col}_lag{lag}" for col in LAG_COLS for lag in range(1, N_LAGS + 1)
    ]
    roll_feat = [f"{col}_roll3" for col in LAG_COLS]
    return lag_feat + roll_feat + STATIC_COLS + ["month_sin", "month_cos"]


# ─────────────────────────────────────────────────────────────────────────────
# Model training
# ─────────────────────────────────────────────────────────────────────────────

def train_forecast_model(df: pd.DataFrame, train_end: str = "2023-12-01"):
    """
    Train the IPC-phase forecasting model.

    Parameters
    ----------
    df        : full panel DataFrame
    train_end : last date (inclusive) to use for training

    Returns
    -------
    model     : fitted sklearn Pipeline
    feat_df   : feature DataFrame (full, including test rows)
    feat_cols : list of feature column names
    report    : dict with classification report on held-out 2024 data
    """
    feat_df = _build_features(df)
    feat_cols = _feature_cols(feat_df)

    # Drop rows with NaN features or target
    model_df = feat_df.dropna(subset=feat_cols + ["ipc_future"]).copy()
    model_df["ipc_future"] = model_df["ipc_future"].astype(int)

    train_mask = model_df["date"] <= pd.Timestamp(train_end)
    test_mask = (model_df["date"] > pd.Timestamp(train_end)) & (
        model_df["date"] <= pd.Timestamp("2024-12-01")
    )

    X_train = model_df.loc[train_mask, feat_cols]
    y_train = model_df.loc[train_mask, "ipc_future"]
    X_test = model_df.loc[test_mask, feat_cols]
    y_test = model_df.loc[test_mask, "ipc_future"]

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=8,
                    min_samples_leaf=3,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)

    report = {}
    if len(X_test) > 0 and len(y_test.unique()) > 1:
        report = classification_report(
            y_test, model.predict(X_test), output_dict=True, zero_division=0
        )

    return model, feat_df, feat_cols, report


# ─────────────────────────────────────────────────────────────────────────────
# Forecast generation
# ─────────────────────────────────────────────────────────────────────────────

def generate_forecasts(
    model,
    feat_df: pd.DataFrame,
    feat_cols: list[str],
    forecast_from: str = "2025-01-01",
) -> pd.DataFrame:
    """
    Generate 6-month-ahead IPC phase probability forecasts.

    Returns
    -------
    pd.DataFrame with columns: country, iso_a3, date, forecast_date,
        prob_phase_1 .. prob_phase_5, predicted_phase, confidence
    """
    classes = model.classes_
    mask = feat_df["date"] >= pd.Timestamp(forecast_from)
    rows = feat_df.loc[mask].dropna(subset=feat_cols)

    if rows.empty:
        return pd.DataFrame()

    X = rows[feat_cols]
    proba = model.predict_proba(X)

    # Map class probabilities to phase columns
    prob_df = pd.DataFrame(proba, columns=[f"prob_phase_{c}" for c in classes])
    for p in range(1, 6):
        col = f"prob_phase_{p}"
        if col not in prob_df.columns:
            prob_df[col] = 0.0

    prob_df = prob_df[[f"prob_phase_{i}" for i in range(1, 6)]]
    prob_df.index = rows.index

    result = rows[["country", "iso_a3", "date", "ipc_phase"]].copy()
    result["forecast_date"] = result["date"] + pd.DateOffset(months=FORECAST_HORIZON)
    result = pd.concat([result.reset_index(drop=True), prob_df.reset_index(drop=True)], axis=1)
    result["predicted_phase"] = result[
        [f"prob_phase_{i}" for i in range(1, 6)]
    ].values.argmax(axis=1) + 1
    result["confidence"] = result[
        [f"prob_phase_{i}" for i in range(1, 6)]
    ].max(axis=1)

    return result.reset_index(drop=True)


def latest_country_forecast(
    forecasts: pd.DataFrame, iso: str
) -> "pd.Series | None":
    """Return the most recent forecast row for a single country."""
    sub = forecasts[forecasts["iso_a3"] == iso]
    if sub.empty:
        return None
    return sub.sort_values("date").iloc[-1]


def feature_importance(model, feat_cols: list[str]) -> pd.DataFrame:
    """Return feature importance from the Random Forest."""
    clf = model.named_steps["clf"]
    importances = clf.feature_importances_
    return (
        pd.DataFrame({"feature": feat_cols, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
