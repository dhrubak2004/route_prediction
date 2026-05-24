"""
Google Maps & Places API integration.

APIs used:
- Distance Matrix API: real travel times between stops
- Routes API: detailed route polylines
- Places API: nearby places, place details
- Geocoding API: address to coordinates

Set GOOGLE_MAPS_API_KEY in environment to enable live calls.
Falls back to haversine-based estimates when key is absent.
"""

import os
import math
import json
import hashlib
import time
import logging
from typing import List, Dict, Optional, Tuple
from functools import lru_cache

import requests

logger = logging.getLogger(__name__)

GOOGLE_MAPS_API_KEY = os.getenv("GOOGLE_MAPS_API_KEY", "")

# ----- Simple file-based cache for Google API responses -----
CACHE_DIR = "data/api_cache"
os.makedirs(CACHE_DIR, exist_ok=True)


def _cache_key(data: str) -> str:
    return hashlib.md5(data.encode()).hexdigest()


def _cache_get(key: str):
    path = os.path.join(CACHE_DIR, f"{key}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def _cache_set(key: str, value):
    path = os.path.join(CACHE_DIR, f"{key}.json")
    with open(path, "w") as f:
        json.dump(value, f)


# ----- Haversine fallback -----
def haversine_km(lat1, lon1, lat2, lon2) -> float:
    R = 6371
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1))*math.cos(math.radians(lat2))*math.sin(dlon/2)**2
    return R * 2 * math.asin(math.sqrt(a))


def _estimate_duration_sec(distance_km: float, avg_speed_kmh: float = 25.0) -> int:
    return int((distance_km / avg_speed_kmh) * 3600)


# ----- Distance Matrix API -----
def get_distance_matrix(
    origins: List[Tuple[float, float]],
    destinations: List[Tuple[float, float]],
    mode: str = "driving"
) -> Dict:
    """
    Call Google Distance Matrix API.
    Returns matrix of {distance_km, duration_sec} for each origin→destination pair.
    Falls back to haversine if no API key.
    """
    if not GOOGLE_MAPS_API_KEY:
        logger.info("No API key — using haversine fallback for distance matrix")
        rows = []
        for o in origins:
            elements = []
            for d in destinations:
                dist = haversine_km(o[0], o[1], d[0], d[1])
                dur = _estimate_duration_sec(dist)
                elements.append({"distance_km": round(dist, 3), "duration_sec": dur, "source": "haversine"})
            rows.append({"elements": elements})
        return {"rows": rows}

    origin_str = "|".join([f"{lat},{lon}" for lat, lon in origins])
    dest_str = "|".join([f"{lat},{lon}" for lat, lon in destinations])
    cache_key = _cache_key(f"dm:{origin_str}:{dest_str}:{mode}")
    cached = _cache_get(cache_key)
    if cached:
        logger.debug("Distance matrix cache hit")
        return cached

    url = "https://maps.googleapis.com/maps/api/distancematrix/json"
    params = {
        "origins": origin_str,
        "destinations": dest_str,
        "mode": mode,
        "departure_time": "now",
        "traffic_model": "best_guess",
        "key": GOOGLE_MAPS_API_KEY,
    }
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()

    # Normalize to internal format
    result = {"rows": []}
    for row in data.get("rows", []):
        elements = []
        for el in row.get("elements", []):
            if el.get("status") == "OK":
                dist_km = el["distance"]["value"] / 1000
                dur_sec = el.get("duration_in_traffic", el["duration"])["value"]
                elements.append({"distance_km": round(dist_km, 3), "duration_sec": dur_sec, "source": "google"})
            else:
                elements.append({"distance_km": None, "duration_sec": None, "source": "error"})
        result["rows"].append({"elements": elements})

    _cache_set(cache_key, result)
    return result


# ----- Routes API -----
def get_route_details(
    origin: Tuple[float, float],
    destination: Tuple[float, float],
    waypoints: Optional[List[Tuple[float, float]]] = None,
    mode: str = "DRIVE"
) -> Dict:
    """
    Call Google Routes API for detailed route info.
    Falls back to distance-matrix estimate when no key.
    """
    if not GOOGLE_MAPS_API_KEY:
        all_points = [origin] + (waypoints or []) + [destination]
        total_dist = sum(
            haversine_km(all_points[i][0], all_points[i][1], all_points[i+1][0], all_points[i+1][1])
            for i in range(len(all_points) - 1)
        )
        return {
            "total_distance_km": round(total_dist, 3),
            "total_duration_sec": _estimate_duration_sec(total_dist),
            "source": "haversine",
        }

    cache_key = _cache_key(f"route:{origin}:{destination}:{waypoints}:{mode}")
    cached = _cache_get(cache_key)
    if cached:
        return cached

    url = "https://routes.googleapis.com/directions/v2:computeRoutes"
    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": GOOGLE_MAPS_API_KEY,
        "X-Goog-FieldMask": "routes.duration,routes.distanceMeters,routes.legs",
    }
    body = {
        "origin": {"location": {"latLng": {"latitude": origin[0], "longitude": origin[1]}}},
        "destination": {"location": {"latLng": {"latitude": destination[0], "longitude": destination[1]}}},
        "travelMode": mode,
        "routingPreference": "TRAFFIC_AWARE",
    }
    if waypoints:
        body["intermediates"] = [
            {"location": {"latLng": {"latitude": wp[0], "longitude": wp[1]}}}
            for wp in waypoints
        ]

    resp = requests.post(url, json=body, headers=headers, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    route = data.get("routes", [{}])[0]
    result = {
        "total_distance_km": round(route.get("distanceMeters", 0) / 1000, 3),
        "total_duration_sec": int(route.get("duration", "0s").replace("s", "")),
        "source": "google_routes",
    }
    _cache_set(cache_key, result)
    return result


# ----- Places API -----
def get_nearby_places(lat: float, lon: float, radius_m: int = 1000, place_type: str = "store") -> List[Dict]:
    """
    Fetch nearby places using Google Places Nearby Search.
    Falls back to empty list if no key.
    """
    if not GOOGLE_MAPS_API_KEY:
        logger.info("No API key — nearby places unavailable")
        return []

    cache_key = _cache_key(f"nearby:{lat}:{lon}:{radius_m}:{place_type}")
    cached = _cache_get(cache_key)
    if cached:
        return cached

    url = "https://maps.googleapis.com/maps/api/place/nearbysearch/json"
    params = {
        "location": f"{lat},{lon}",
        "radius": radius_m,
        "type": place_type,
        "key": GOOGLE_MAPS_API_KEY,
    }
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    places = [
        {
            "place_id": r.get("place_id"),
            "name": r.get("name"),
            "lat": r["geometry"]["location"]["lat"],
            "lon": r["geometry"]["location"]["lng"],
            "rating": r.get("rating"),
            "vicinity": r.get("vicinity"),
        }
        for r in data.get("results", [])
    ]
    _cache_set(cache_key, places)
    return places


def get_place_details(place_id: str) -> Dict:
    """Fetch details for a specific place."""
    if not GOOGLE_MAPS_API_KEY:
        return {"place_id": place_id, "source": "unavailable"}

    cache_key = _cache_key(f"place:{place_id}")
    cached = _cache_get(cache_key)
    if cached:
        return cached

    url = "https://maps.googleapis.com/maps/api/place/details/json"
    params = {
        "place_id": place_id,
        "fields": "name,geometry,formatted_address,opening_hours,rating,business_status",
        "key": GOOGLE_MAPS_API_KEY,
    }
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    result = resp.json().get("result", {})
    _cache_set(cache_key, result)
    return result


def geocode(address: str) -> Optional[Tuple[float, float]]:
    """Convert address string to (lat, lon). Returns None if unavailable."""
    if not GOOGLE_MAPS_API_KEY:
        return None

    cache_key = _cache_key(f"geocode:{address}")
    cached = _cache_get(cache_key)
    if cached:
        return tuple(cached)

    url = "https://maps.googleapis.com/maps/api/geocode/json"
    params = {"address": address, "key": GOOGLE_MAPS_API_KEY}
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    results = resp.json().get("results", [])
    if not results:
        return None
    loc = results[0]["geometry"]["location"]
    coords = (loc["lat"], loc["lng"])
    _cache_set(cache_key, list(coords))
    return coords


def get_traffic_estimate(lat: float, lon: float, hour: int) -> str:
    """Estimate traffic category at a location and hour."""
    if hour in range(7, 10) or hour in range(16, 20):
        return "heavy"
    elif hour in range(10, 16):
        return "moderate"
    return "light"
