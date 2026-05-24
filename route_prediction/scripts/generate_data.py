"""
Synthetic dataset generator for route prediction system.
Generates 1000+ trip records, 10+ drivers, 50+ locations.
"""

import pandas as pd
import numpy as np
import random
import json
from datetime import datetime, timedelta
import os

random.seed(42)
np.random.seed(42)

# --- 50+ Locations (stores) spread across a city grid ---
LOCATIONS = [
    {"id": f"S{i:02d}", "name": f"Store_{i:02d}", "lat": 23.0 + random.uniform(-0.15, 0.15),
     "lon": 72.55 + random.uniform(-0.10, 0.10), "region": random.choice(["North", "South", "East", "West", "Central"]),
     "store_density": random.choice(["High", "Medium", "Low"])}
    for i in range(1, 56)
]

# --- 10+ Drivers ---
DRIVERS = [f"D{i:02d}" for i in range(1, 13)]

DRIVER_PROFILES = {
    d: {
        "avg_speed_kmh": random.uniform(18, 35),
        "daily_visit_capacity": random.randint(6, 12),
        "efficiency_score": random.uniform(0.65, 0.95),
    }
    for d in DRIVERS
}

def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1))*np.cos(np.radians(lat2))*np.sin(dlon/2)**2
    return R * 2 * np.arcsin(np.sqrt(a))

def generate_trip_records():
    records = []
    start_date = datetime(2026, 1, 1)
    end_date = datetime(2026, 5, 15)
    delta = end_date - start_date
    dates = [start_date + timedelta(days=i) for i in range(delta.days + 1)
             if (start_date + timedelta(days=i)).weekday() < 6]  # Mon–Sat

    loc_lookup = {l["id"]: l for l in LOCATIONS}

    for driver in DRIVERS:
        profile = DRIVER_PROFILES[driver]
        capacity = profile["daily_visit_capacity"]
        for date in dates:
            # Skip ~15% of days (driver off)
            if random.random() < 0.15:
                continue

            num_stops = random.randint(max(3, capacity - 3), capacity)
            selected_locs = random.sample(LOCATIONS, num_stops)

            # Greedy nearest-neighbor route
            route = [selected_locs[0]]
            remaining = selected_locs[1:]
            while remaining:
                last = route[-1]
                nearest = min(remaining, key=lambda l: haversine(last["lat"], last["lon"], l["lat"], l["lon"]))
                route.append(nearest)
                remaining.remove(nearest)

            current_time = datetime(date.year, date.month, date.day, 8, 30)
            prev_loc = None

            for stop in route:
                if prev_loc:
                    dist = haversine(prev_loc["lat"], prev_loc["lon"], stop["lat"], stop["lon"])
                    speed = profile["avg_speed_kmh"] * random.uniform(0.7, 1.1)
                    travel_min = (dist / speed) * 60
                    # Add traffic noise based on hour
                    hour = current_time.hour
                    traffic_factor = 1.4 if hour in [8, 9, 17, 18] else 1.0
                    travel_min *= traffic_factor
                    current_time += timedelta(minutes=travel_min)

                visit_duration = random.randint(10, 45)
                records.append({
                    "driver_id": driver,
                    "date": date.strftime("%Y-%m-%d"),
                    "day_of_week": date.strftime("%A"),
                    "week_number": date.isocalendar()[1],
                    "stop_id": stop["id"],
                    "stop_name": stop["name"],
                    "latitude": round(stop["lat"], 6),
                    "longitude": round(stop["lon"], 6),
                    "region": stop["region"],
                    "store_density": stop["store_density"],
                    "visit_time": current_time.strftime("%H:%M"),
                    "visit_duration_min": visit_duration,
                    "stop_order": route.index(stop) + 1,
                    "total_stops": len(route),
                    "avg_driver_speed": round(profile["avg_speed_kmh"], 2),
                    "driver_efficiency": round(profile["efficiency_score"], 3),
                    "is_weekend": 1 if date.weekday() == 5 else 0,
                    "hour": current_time.hour,
                })
                current_time += timedelta(minutes=visit_duration)
                prev_loc = stop

    return pd.DataFrame(records)

def compute_route_features(df):
    """Aggregate route-level features per driver per date."""
    loc_lookup = {l["id"]: l for l in LOCATIONS}

    route_features = []
    for (driver, date), group in df.groupby(["driver_id", "date"]):
        group = group.sort_values("stop_order")
        lats = group["latitude"].tolist()
        lons = group["longitude"].tolist()

        total_dist = sum(
            haversine(lats[i], lons[i], lats[i+1], lons[i+1])
            for i in range(len(lats)-1)
        )
        total_time = group["visit_duration_min"].sum()
        start_hour = int(group["visit_time"].iloc[0].split(":")[0])

        route_features.append({
            "driver_id": driver,
            "date": date,
            "total_distance_km": round(total_dist, 3),
            "total_visit_duration_min": total_time,
            "stop_count": len(group),
            "start_hour": start_hour,
            "day_of_week": group["day_of_week"].iloc[0],
            "week_number": group["week_number"].iloc[0],
            "is_weekend": group["is_weekend"].iloc[0],
            "avg_driver_speed": group["avg_driver_speed"].iloc[0],
            "driver_efficiency": group["driver_efficiency"].iloc[0],
        })
    return pd.DataFrame(route_features)

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)

    print("Generating trip records...")
    df = generate_trip_records()
    df.to_csv("data/trip_records.csv", index=False)
    print(f"  ✓ {len(df)} trip records saved → data/trip_records.csv")

    print("Computing route features...")
    rf = compute_route_features(df)
    rf.to_csv("data/route_features.csv", index=False)
    print(f"  ✓ {len(rf)} route-level rows → data/route_features.csv")

    print("Saving location metadata...")
    pd.DataFrame(LOCATIONS).to_csv("data/locations.csv", index=False)
    print(f"  ✓ {len(LOCATIONS)} locations → data/locations.csv")

    print("Saving driver profiles...")
    pd.DataFrame([{"driver_id": k, **v} for k, v in DRIVER_PROFILES.items()]).to_csv("data/driver_profiles.csv", index=False)
    print(f"  ✓ Driver profiles saved → data/driver_profiles.csv")

    print(f"\nSummary:")
    print(f"  Drivers : {df['driver_id'].nunique()}")
    print(f"  Locations: {df['stop_id'].nunique()}")
    print(f"  Records  : {len(df)}")
