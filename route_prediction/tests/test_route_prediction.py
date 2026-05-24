"""
Unit tests for route prediction system.
Run with: pytest tests/ -v
"""

import sys
import os
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# ---- Optimizer tests ----
from model.optimizer import (
    haversine, build_distance_matrix, nearest_neighbor_route,
    two_opt_improve, route_distance, optimize_route, estimate_travel_time
)

SAMPLE_LOCS = [
    {"id": "A", "lat": 23.00, "lon": 72.55},
    {"id": "B", "lat": 23.05, "lon": 72.58},
    {"id": "C", "lat": 23.02, "lon": 72.60},
    {"id": "D", "lat": 22.98, "lon": 72.57},
    {"id": "E", "lat": 23.08, "lon": 72.54},
]


class TestHaversine:
    def test_same_point(self):
        assert haversine(23.0, 72.0, 23.0, 72.0) == pytest.approx(0.0, abs=1e-6)

    def test_known_distance(self):
        # ~6.7 km between two close points
        d = haversine(23.00, 72.55, 23.05, 72.58)
        assert 5.0 < d < 9.0

    def test_positive(self):
        d = haversine(22.0, 71.0, 23.0, 72.0)
        assert d > 0


class TestDistanceMatrix:
    def test_shape(self):
        mat = build_distance_matrix(SAMPLE_LOCS)
        assert mat.shape == (5, 5)

    def test_diagonal_zero(self):
        mat = build_distance_matrix(SAMPLE_LOCS)
        for i in range(len(SAMPLE_LOCS)):
            assert mat[i][i] == pytest.approx(0.0, abs=1e-6)

    def test_symmetry(self):
        mat = build_distance_matrix(SAMPLE_LOCS)
        for i in range(len(SAMPLE_LOCS)):
            for j in range(len(SAMPLE_LOCS)):
                assert mat[i][j] == pytest.approx(mat[j][i], rel=1e-4)


class TestNearestNeighbor:
    def test_visits_all(self):
        mat = build_distance_matrix(SAMPLE_LOCS)
        route = nearest_neighbor_route(SAMPLE_LOCS, mat)
        assert sorted(route) == list(range(len(SAMPLE_LOCS)))

    def test_starts_at_zero(self):
        mat = build_distance_matrix(SAMPLE_LOCS)
        route = nearest_neighbor_route(SAMPLE_LOCS, mat)
        assert route[0] == 0


class TestTwoOpt:
    def test_improves_or_equal(self):
        mat = build_distance_matrix(SAMPLE_LOCS)
        initial = nearest_neighbor_route(SAMPLE_LOCS, mat)
        improved = two_opt_improve(initial, mat)
        assert route_distance(improved, mat) <= route_distance(initial, mat) + 1e-6

    def test_all_stops_present(self):
        mat = build_distance_matrix(SAMPLE_LOCS)
        route = nearest_neighbor_route(SAMPLE_LOCS, mat)
        improved = two_opt_improve(route, mat)
        assert sorted(improved) == list(range(len(SAMPLE_LOCS)))


class TestOptimizeRoute:
    def test_output_keys(self):
        result = optimize_route(SAMPLE_LOCS)
        assert "optimized_order" in result
        assert "total_distance_km" in result
        assert "route_score" in result

    def test_all_ids_present(self):
        result = optimize_route(SAMPLE_LOCS)
        input_ids = {l["id"] for l in SAMPLE_LOCS}
        output_ids = set(result["optimized_order"])
        assert input_ids == output_ids

    def test_single_location(self):
        result = optimize_route([SAMPLE_LOCS[0]])
        assert result["optimized_order"] == ["A"]
        assert result["total_distance_km"] == 0.0

    def test_empty(self):
        result = optimize_route([])
        assert result["optimized_order"] == []

    def test_route_score_range(self):
        result = optimize_route(SAMPLE_LOCS)
        assert 0.0 <= result["route_score"] <= 1.0

    def test_distance_positive(self):
        result = optimize_route(SAMPLE_LOCS)
        assert result["total_distance_km"] >= 0


class TestEstimateTravelTime:
    def test_returns_positive(self):
        t = estimate_travel_time(SAMPLE_LOCS)
        assert t > 0

    def test_single_stop(self):
        t = estimate_travel_time([SAMPLE_LOCS[0]])
        assert t > 0


# ---- Feature engineering tests ----
from model.features import build_time_features, build_route_features, get_traffic_category
import pandas as pd


class TestTimeFeatures:
    def make_df(self):
        return pd.DataFrame([{
            "driver_id": "D01", "date": "2026-05-20", "stop_count": 6,
            "total_distance_km": 25.0, "total_visit_duration_min": 120,
            "start_hour": 9, "day_of_week": "Wednesday", "week_number": 21,
            "is_weekend": 0, "avg_driver_speed": 25.0, "driver_efficiency": 0.8,
        }])

    def test_day_of_week_num(self):
        df = build_time_features(self.make_df())
        assert "day_of_week_num" in df.columns

    def test_is_weekend_correct(self):
        df = build_time_features(self.make_df())
        assert df["is_weekend"].iloc[0] == 0  # Wednesday

    def test_month_extracted(self):
        df = build_time_features(self.make_df())
        assert df["month"].iloc[0] == 5


class TestRouteFeatures:
    def make_df(self):
        return pd.DataFrame([{
            "stop_count": 5, "total_distance_km": 20.0,
            "total_visit_duration_min": 100,
        }])

    def test_distance_per_stop(self):
        df = build_route_features(self.make_df())
        assert "distance_per_stop" in df.columns
        assert df["distance_per_stop"].iloc[0] == pytest.approx(4.0)

    def test_route_density(self):
        df = build_route_features(self.make_df())
        assert "route_density" in df.columns
        assert df["route_density"].iloc[0] > 0


class TestTrafficCategory:
    def test_peak_morning(self):
        assert get_traffic_category(8) == "peak_morning"

    def test_peak_evening(self):
        assert get_traffic_category(17) == "peak_evening"

    def test_off_peak(self):
        assert get_traffic_category(14) == "off_peak"


# ---- Schema validation tests ----
from api.schemas import DailyPredictRequest, WeeklyPredictRequest
import pydantic


class TestSchemas:
    def test_valid_daily_request(self):
        req = DailyPredictRequest(driver_id="D01", date="2026-05-20", locations=["S01", "S02"])
        assert req.driver_id == "D01"

    def test_invalid_date_format(self):
        with pytest.raises(pydantic.ValidationError):
            DailyPredictRequest(driver_id="D01", date="20-05-2026", locations=["S01"])

    def test_valid_weekly_request(self):
        req = WeeklyPredictRequest(driver_id="D01", week="2026-W20")
        assert req.week == "2026-W20"

    def test_invalid_week_format(self):
        with pytest.raises(pydantic.ValidationError):
            WeeklyPredictRequest(driver_id="D01", week="2026-20")

    def test_empty_locations_fails(self):
        with pytest.raises(pydantic.ValidationError):
            DailyPredictRequest(driver_id="D01", date="2026-05-20", locations=[])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
