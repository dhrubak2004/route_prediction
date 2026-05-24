"""
Core prediction logic: daily and weekly route prediction.
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from model.optimizer import optimize_route, estimate_travel_time, haversine
from model.train import predict_efficiency, predict_travel_time, load_metrics, EFFICIENCY_MODEL_PATH
from api.google_maps import get_distance_matrix, get_traffic_estimate, GOOGLE_MAPS_API_KEY

DATA_DIR = "data"

DAY_NAMES = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday"]


def _load_locations() -> Dict[str, Dict]:
    path = os.path.join(DATA_DIR, "locations.csv")
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    return {row["id"]: row.to_dict() for _, row in df.iterrows()}


def _load_driver_profiles() -> Dict[str, Dict]:
    path = os.path.join(DATA_DIR, "driver_profiles.csv")
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    return {row["driver_id"]: row.to_dict() for _, row in df.iterrows()}


def _load_trip_history() -> pd.DataFrame:
    path = os.path.join(DATA_DIR, "trip_records.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path)


def model_is_loaded() -> bool:
    return os.path.exists(EFFICIENCY_MODEL_PATH)


def data_is_available() -> bool:
    return os.path.exists(os.path.join(DATA_DIR, "trip_records.csv"))


def predict_daily(driver_id: str, date_str: str, location_ids: List[str]) -> Dict:
    locations_db = _load_locations()
    driver_profiles = _load_driver_profiles()

    # Resolve location objects
    locs = []
    for loc_id in location_ids:
        if loc_id in locations_db:
            loc = locations_db[loc_id]
            locs.append({"id": loc_id, "lat": float(loc["lat"]), "lon": float(loc["lon"])})
        else:
            # Unknown location — skip gracefully
            continue

    if not locs:
        return {
            "driver_id": driver_id,
            "date": date_str,
            "recommended_route": location_ids,
            "predicted_time": "unknown",
            "confidence": 0.0,
            "total_distance_km": 0.0,
            "route_score": 0.0,
        }

    # Get driver profile
    profile = driver_profiles.get(driver_id, {"avg_driver_speed_kmh": 25.0, "driver_efficiency": 0.75})
    avg_speed = float(profile.get("avg_driver_speed_kmh", profile.get("avg_driver_speed", 25.0)))
    efficiency = float(profile.get("efficiency_score", profile.get("driver_efficiency", 0.75)))

    # Optimize route
    opt = optimize_route(locs, use_clustering=len(locs) >= 4)
    ordered_ids = opt["optimized_order"]
    total_dist = opt["total_distance_km"]
    route_score = opt["route_score"]

    # Parse date for features
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    hour = 9  # Default start hour
    traffic_cat = get_traffic_estimate(locs[0]["lat"], locs[0]["lon"], hour)

    # Feature dict for ML prediction
    features = {
        "stop_count": len(locs),
        "total_distance_km": total_dist,
        "total_visit_duration_min": len(locs) * 20,
        "start_hour": hour,
        "day_of_week_num": dt.weekday(),
        "is_weekend": 1 if dt.weekday() == 5 else 0,
        "month": dt.month,
        "week_of_year": dt.isocalendar()[1],
        "distance_per_stop": total_dist / max(len(locs), 1),
        "time_per_stop": 20.0,
        "route_density": len(locs) / max(total_dist, 0.1),
        "avg_driver_speed": avg_speed,
        "driver_efficiency": efficiency,
        "is_peak_hour": 1 if hour in range(7, 10) else 0,
        "is_month_start": 1 if dt.day <= 5 else 0,
    }

    # ML-predicted travel time
    if model_is_loaded():
        predicted_mins = predict_travel_time(features)
        confidence = float(np.clip(predict_efficiency(features), 0.5, 0.99))
    else:
        predicted_mins = estimate_travel_time(locs, avg_speed) * 60
        confidence = round(route_score * 0.9, 2)

    predicted_hours = round(predicted_mins / 60, 1) if predicted_mins > 60 else round(predicted_mins / 60, 2)

    # Try Google Distance Matrix if key available
    google_used = False
    traffic_note = None
    if GOOGLE_MAPS_API_KEY and len(locs) <= 10:
        try:
            ordered_locs = [next(l for l in locs if l["id"] == oid) for oid in ordered_ids]
            pairs = [(l["lat"], l["lon"]) for l in ordered_locs]
            matrix = get_distance_matrix(pairs[:-1], pairs[1:])
            google_total_sec = sum(
                row["elements"][0].get("duration_sec", 0)
                for row in matrix.get("rows", [])
                if row["elements"][0].get("duration_sec")
            )
            if google_total_sec:
                predicted_hours = round(google_total_sec / 3600 + len(locs) * 20 / 60, 1)
                google_used = True
            traffic_note = f"Traffic at {hour}:00 is estimated as {traffic_cat}"
        except Exception:
            pass

    return {
        "driver_id": driver_id,
        "date": date_str,
        "recommended_route": ordered_ids,
        "predicted_time": f"{predicted_hours} hours",
        "confidence": round(confidence, 2),
        "total_distance_km": total_dist,
        "route_score": route_score,
        "traffic_note": traffic_note,
        "google_api_used": google_used,
    }


def predict_weekly(driver_id: str, week_str: str) -> Dict:
    """
    Weekly prediction: distribute historical stops across weekdays.
    Uses trip history to find frequently visited locations per day.
    """
    locations_db = _load_locations()
    driver_profiles = _load_driver_profiles()

    # Parse week
    year, week_num = int(week_str[:4]), int(week_str[6:])
    monday = datetime.strptime(f"{year}-W{week_num:02d}-1", "%Y-W%W-%w")

    # Load trip history for this driver
    trips = _load_trip_history()
    driver_trips = trips[trips["driver_id"] == driver_id] if not trips.empty else pd.DataFrame()

    schedule = {}
    weekly_dist = 0.0
    total_stops = 0
    all_stop_ids = list(locations_db.keys())

    for i, day_name in enumerate(DAY_NAMES):
        day_date = monday + timedelta(days=i)
        day_num = day_date.weekday()

        if not driver_trips.empty:
            # Use historical same-weekday stops
            hist = driver_trips[driver_trips["day_of_week"] == day_date.strftime("%A")]
            if len(hist) > 0:
                freq = hist["stop_id"].value_counts().head(8)
                day_stops = freq.index.tolist()
            else:
                day_stops = all_stop_ids[:6]
        else:
            day_stops = all_stop_ids[i * 5:(i+1) * 5] or all_stop_ids[:5]

        # Optimize daily route
        locs = [{"id": s, "lat": float(locations_db[s]["lat"]), "lon": float(locations_db[s]["lon"])}
                for s in day_stops if s in locations_db]

        if locs:
            opt = optimize_route(locs)
            schedule[day_name] = opt["optimized_order"]
            weekly_dist += opt["total_distance_km"]
            total_stops += len(opt["optimized_order"])
        else:
            schedule[day_name] = day_stops

    return {
        "driver_id": driver_id,
        "week": week_str,
        "schedule": schedule,
        "weekly_distance": f"{round(weekly_dist, 1)}km",
        "total_stops": total_stops,
        "avg_daily_stops": round(total_stops / 6, 1),
    }
