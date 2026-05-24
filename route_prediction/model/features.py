"""
Feature engineering for route prediction.
Builds time, route, driver, and location features.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

SCALER_PATH = "model/scaler.pkl"
ENCODER_PATH = "model/label_encoders.pkl"

DAY_MAP = {
    "Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3,
    "Friday": 4, "Saturday": 5, "Sunday": 6
}

TRAFFIC_HOURS = {
    "peak_morning": list(range(7, 10)),
    "peak_evening": list(range(16, 20)),
    "off_peak": list(range(10, 16)) + list(range(20, 24)) + list(range(0, 7)),
}

def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1))*np.cos(np.radians(lat2))*np.sin(dlon/2)**2
    return R * 2 * np.arcsin(np.sqrt(a))

def get_traffic_category(hour: int) -> str:
    if hour in TRAFFIC_HOURS["peak_morning"]:
        return "peak_morning"
    elif hour in TRAFFIC_HOURS["peak_evening"]:
        return "peak_evening"
    return "off_peak"

def build_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add time-based features."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["day_of_week_num"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["date"].dt.dayofweek == 5).astype(int)
    df["is_month_start"] = df["date"].dt.is_month_start.astype(int)
    df["is_month_end"] = df["date"].dt.is_month_end.astype(int)

    if "start_hour" in df.columns:
        df["traffic_category"] = df["start_hour"].apply(get_traffic_category)
        df["is_peak_hour"] = df["start_hour"].apply(
            lambda h: 1 if h in TRAFFIC_HOURS["peak_morning"] + TRAFFIC_HOURS["peak_evening"] else 0
        )
    return df

def build_route_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute route-level aggregated features."""
    df = df.copy()
    if "total_distance_km" in df.columns:
        df["distance_per_stop"] = df["total_distance_km"] / df["stop_count"].clip(lower=1)
        df["time_per_stop"] = df["total_visit_duration_min"] / df["stop_count"].clip(lower=1)
        df["route_density"] = df["stop_count"] / df["total_distance_km"].clip(lower=0.1)
    return df

def build_driver_features(df: pd.DataFrame, driver_profiles: pd.DataFrame) -> pd.DataFrame:
    """Merge and enrich driver-level features."""
    df = df.copy()
    df = df.merge(driver_profiles, on="driver_id", how="left")
    if "avg_driver_speed" in df.columns:
        df["speed_efficiency_ratio"] = df["avg_driver_speed"] / df["driver_efficiency"].clip(lower=0.01)
    return df

def build_location_features(trips: pd.DataFrame, locations: pd.DataFrame) -> pd.DataFrame:
    """Add per-location features to trip records."""
    density_map = {"High": 3, "Medium": 2, "Low": 1}
    locations = locations.copy()
    locations["density_score"] = locations["store_density"].map(density_map)
    trips = trips.merge(
        locations[["id", "region", "density_score"]].rename(columns={"id": "stop_id"}),
        on="stop_id", how="left", suffixes=("", "_loc")
    )
    return trips

def encode_categoricals(df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
    """Label-encode categorical columns."""
    df = df.copy()
    cat_cols = [c for c in ["region", "traffic_category", "day_of_week", "store_density"] if c in df.columns]
    encoders = {}

    if fit:
        for col in cat_cols:
            le = LabelEncoder()
            df[col + "_enc"] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        os.makedirs("model", exist_ok=True)
        joblib.dump(encoders, ENCODER_PATH)
    else:
        if os.path.exists(ENCODER_PATH):
            encoders = joblib.load(ENCODER_PATH)
        for col in cat_cols:
            if col in encoders:
                le = encoders[col]
                df[col + "_enc"] = df[col].astype(str).apply(
                    lambda x: le.transform([x])[0] if x in le.classes_ else -1
                )
    return df

def scale_features(df: pd.DataFrame, feature_cols: list, fit: bool = True) -> np.ndarray:
    """Scale numerical features."""
    X = df[feature_cols].fillna(0).values
    if fit:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        os.makedirs("model", exist_ok=True)
        joblib.dump(scaler, SCALER_PATH)
    else:
        scaler = joblib.load(SCALER_PATH)
        X_scaled = scaler.transform(X)
    return X_scaled

ROUTE_FEATURE_COLS = [
    "stop_count", "total_distance_km", "total_visit_duration_min",
    "start_hour", "day_of_week_num", "is_weekend", "month", "week_of_year",
    "distance_per_stop", "time_per_stop", "route_density",
    "avg_driver_speed", "driver_efficiency",
    "is_peak_hour", "is_month_start",
]

def full_pipeline(route_df: pd.DataFrame, driver_profiles: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
    """Run the full feature engineering pipeline."""
    df = build_time_features(route_df)
    df = build_route_features(df)
    df = build_driver_features(df, driver_profiles)
    df = encode_categoricals(df, fit=fit)
    return df
