"""
Route optimization using:
1. K-Means clustering for area grouping
2. Nearest-Neighbor heuristic for initial route
3. 2-opt improvement for local optimization
"""

import numpy as np
from sklearn.cluster import KMeans
from typing import List, Dict, Tuple
import math


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1))*math.cos(math.radians(lat2))*math.sin(dlon/2)**2
    return R * 2 * math.asin(math.sqrt(a))


def build_distance_matrix(locations: List[Dict]) -> np.ndarray:
    n = len(locations)
    mat = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                mat[i][j] = haversine(
                    locations[i]["lat"], locations[i]["lon"],
                    locations[j]["lat"], locations[j]["lon"]
                )
    return mat


def nearest_neighbor_route(locations: List[Dict], dist_matrix: np.ndarray) -> List[int]:
    """Greedy nearest-neighbor starting from index 0."""
    n = len(locations)
    visited = [False] * n
    route = [0]
    visited[0] = True

    for _ in range(n - 1):
        last = route[-1]
        nearest = min(
            (j for j in range(n) if not visited[j]),
            key=lambda j: dist_matrix[last][j]
        )
        route.append(nearest)
        visited[nearest] = True
    return route


def two_opt_improve(route: List[int], dist_matrix: np.ndarray, max_iter: int = 100) -> List[int]:
    """2-opt local search to improve route."""
    best = route[:]
    improved = True
    iteration = 0

    while improved and iteration < max_iter:
        improved = False
        iteration += 1
        for i in range(1, len(best) - 1):
            for j in range(i + 1, len(best)):
                new_route = best[:i] + best[i:j+1][::-1] + best[j+1:]
                old_cost = route_distance(best, dist_matrix)
                new_cost = route_distance(new_route, dist_matrix)
                if new_cost < old_cost - 1e-6:
                    best = new_route
                    improved = True
    return best


def route_distance(route: List[int], dist_matrix: np.ndarray) -> float:
    return sum(dist_matrix[route[i]][route[i+1]] for i in range(len(route)-1))


def cluster_locations(locations: List[Dict], n_clusters: int = None) -> List[int]:
    """Cluster locations using K-Means for area grouping."""
    if len(locations) < 2:
        return [0] * len(locations)
    coords = np.array([[l["lat"], l["lon"]] for l in locations])
    n_clusters = n_clusters or min(max(2, len(locations)//4), 8)
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    return km.fit_predict(coords).tolist()


def optimize_route(locations: List[Dict], use_clustering: bool = True) -> Dict:
    """
    Full route optimization pipeline.

    Args:
        locations: list of dicts with keys: id, lat, lon
        use_clustering: whether to use K-Means area clustering

    Returns:
        dict with optimized_order (list of ids), total_distance_km, route_score
    """
    if not locations:
        return {"optimized_order": [], "total_distance_km": 0.0, "route_score": 0.0}

    if len(locations) == 1:
        return {
            "optimized_order": [locations[0]["id"]],
            "total_distance_km": 0.0,
            "route_score": 1.0
        }

    dist_matrix = build_distance_matrix(locations)

    if use_clustering and len(locations) >= 4:
        clusters = cluster_locations(locations)
        # Sort locations by cluster then apply NN within each cluster
        cluster_groups: Dict[int, List[int]] = {}
        for idx, cl in enumerate(clusters):
            cluster_groups.setdefault(cl, []).append(idx)

        ordered_indices = []
        for cl in sorted(cluster_groups.keys()):
            group = cluster_groups[cl]
            if len(group) > 1:
                sub_locs = [locations[i] for i in group]
                sub_dist = np.array([[dist_matrix[a][b] for b in group] for a in group])
                sub_route = nearest_neighbor_route(sub_locs, sub_dist)
                sub_route = two_opt_improve(sub_route, sub_dist)
                ordered_indices.extend([group[i] for i in sub_route])
            else:
                ordered_indices.extend(group)
        route = ordered_indices
    else:
        route = nearest_neighbor_route(locations, dist_matrix)
        route = two_opt_improve(route, dist_matrix)

    total_dist = route_distance(route, dist_matrix)

    # Compare with random baseline for confidence
    n_samples = 10
    random_dists = []
    for _ in range(n_samples):
        rnd = list(range(len(locations)))
        np.random.shuffle(rnd)
        random_dists.append(route_distance(rnd, dist_matrix))
    avg_random = np.mean(random_dists) if random_dists else total_dist + 1
    route_score = float(np.clip(1 - (total_dist / (avg_random + 1e-6)), 0.3, 0.99))

    return {
        "optimized_order": [locations[i]["id"] for i in route],
        "total_distance_km": round(total_dist, 3),
        "route_score": round(route_score, 3),
    }


def estimate_travel_time(locations: List[Dict], avg_speed_kmh: float = 25.0,
                          visit_duration_per_stop_min: float = 20.0) -> float:
    """Estimate total route time in hours."""
    if len(locations) < 2:
        return round(visit_duration_per_stop_min / 60, 2)
    dist_matrix = build_distance_matrix(locations)
    route = nearest_neighbor_route(locations, dist_matrix)
    dist = route_distance(route, dist_matrix)
    drive_hours = dist / avg_speed_kmh
    visit_hours = len(locations) * visit_duration_per_stop_min / 60
    return round(drive_hours + visit_hours, 2)
