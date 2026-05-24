"""
ML Model: XGBoost for route efficiency scoring + travel time prediction.

Model selection justification:
- XGBoost is fast, interpretable, and handles tabular features well
- Ideal for ~6-month experience level as per assignment
- Handles missing values natively, no need for imputation
- Combined with K-Means + 2-opt heuristic for actual route ordering
  (pure ML for sequencing requires LSTM/transformer; XGBoost predicts efficiency)
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from model.features import (
    full_pipeline, ROUTE_FEATURE_COLS, scale_features, SCALER_PATH
)

MODEL_DIR = "model"
EFFICIENCY_MODEL_PATH = os.path.join(MODEL_DIR, "xgb_efficiency.pkl")
TIME_MODEL_PATH = os.path.join(MODEL_DIR, "xgb_time.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")

FEATURE_COLS = [
    "stop_count", "total_distance_km", "total_visit_duration_min",
    "start_hour", "day_of_week_num", "is_weekend", "month", "week_of_year",
    "distance_per_stop", "time_per_stop", "route_density",
    "avg_driver_speed", "driver_efficiency", "is_peak_hour",
]


def load_data():
    route_df = pd.read_csv("data/route_features.csv")
    driver_df = pd.read_csv("data/driver_profiles.csv")
    return route_df, driver_df


def train(retrain: bool = False):
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("Loading data...")
    route_df, driver_df = load_data()

    print("Running feature pipeline...")
    df = full_pipeline(route_df, driver_df, fit=True)

    available_cols = [c for c in FEATURE_COLS if c in df.columns]
    X = df[available_cols].fillna(0)
    y_efficiency = df["driver_efficiency"].values          # predict route efficiency
    y_time = df["total_visit_duration_min"].values         # predict total trip time

    X_tr, X_te, ye_tr, ye_te, yt_tr, yt_te = train_test_split(
        X, y_efficiency, y_time, test_size=0.2, random_state=42
    )

    print("Training XGBoost (efficiency)...")
    model_eff = xgb.XGBRegressor(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1
    )
    model_eff.fit(X_tr, ye_tr, eval_set=[(X_te, ye_te)], verbose=False)

    print("Training XGBoost (travel time)...")
    model_time = xgb.XGBRegressor(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1
    )
    model_time.fit(X_tr, yt_tr, eval_set=[(X_te, yt_te)], verbose=False)

    # Metrics
    eff_pred = model_eff.predict(X_te)
    time_pred = model_time.predict(X_te)

    metrics = {
        "efficiency_mae": round(float(mean_absolute_error(ye_te, eff_pred)), 4),
        "efficiency_r2": round(float(r2_score(ye_te, eff_pred)), 4),
        "time_mae_min": round(float(mean_absolute_error(yt_te, time_pred)), 2),
        "time_r2": round(float(r2_score(yt_te, time_pred)), 4),
        "train_samples": int(len(X_tr)),
        "test_samples": int(len(X_te)),
        "features_used": available_cols,
    }

    print("\n=== Model Metrics ===")
    for k, v in metrics.items():
        if not isinstance(v, list):
            print(f"  {k}: {v}")

    joblib.dump(model_eff, EFFICIENCY_MODEL_PATH)
    joblib.dump(model_time, TIME_MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n  ✓ Models saved to {MODEL_DIR}/")
    return metrics


def predict_efficiency(features: dict) -> float:
    """Predict route efficiency score from feature dict."""
    model = joblib.load(EFFICIENCY_MODEL_PATH)
    df = pd.DataFrame([features])
    available = [c for c in FEATURE_COLS if c in df.columns]
    X = df[available].fillna(0)

    # Fill missing columns with 0
    for col in FEATURE_COLS:
        if col not in X.columns:
            X[col] = 0
    X = X[[c for c in FEATURE_COLS if c in X.columns]]
    return float(np.clip(model.predict(X)[0], 0, 1))


def predict_travel_time(features: dict) -> float:
    """Predict total travel time in minutes."""
    model = joblib.load(TIME_MODEL_PATH)
    df = pd.DataFrame([features])
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0
    X = df[[c for c in FEATURE_COLS if c in df.columns]].fillna(0)
    return float(max(0, model.predict(X)[0]))


def load_metrics() -> dict:
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            return json.load(f)
    return {}


if __name__ == "__main__":
    train()
