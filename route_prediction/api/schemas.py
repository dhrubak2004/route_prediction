"""Pydantic request/response schemas for the Route Prediction API."""

from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict
from datetime import date


class LocationInput(BaseModel):
    id: str = Field(..., description="Unique location/store identifier")
    lat: Optional[float] = Field(None, description="Latitude (fetched from DB if omitted)")
    lon: Optional[float] = Field(None, description="Longitude (fetched from DB if omitted)")


class DailyPredictRequest(BaseModel):
    driver_id: str = Field(..., example="D01")
    date: str = Field(..., example="2026-05-20", description="ISO date YYYY-MM-DD")
    locations: List[str] = Field(..., min_items=1, example=["S01", "S02", "S03", "S04"])

    @validator("date")
    def validate_date(cls, v):
        from datetime import datetime
        datetime.strptime(v, "%Y-%m-%d")
        return v


class DailyPredictResponse(BaseModel):
    driver_id: str
    date: str
    recommended_route: List[str]
    predicted_time: str
    confidence: float
    total_distance_km: float
    route_score: float
    traffic_note: Optional[str] = None
    google_api_used: bool = False


class WeeklyPredictRequest(BaseModel):
    driver_id: str = Field(..., example="D01")
    week: str = Field(..., example="2026-W20", description="ISO week format YYYY-Www")

    @validator("week")
    def validate_week(cls, v):
        import re
        if not re.match(r"^\d{4}-W(0[1-9]|[1-4]\d|5[0-3])$", v):
            raise ValueError("week must be in format YYYY-Www (e.g. 2026-W20)")
        return v


class WeeklyPredictResponse(BaseModel):
    driver_id: str
    week: str
    schedule: Dict[str, List[str]]   # {"monday": ["S01","S02"], ...}
    weekly_distance: str
    total_stops: int
    avg_daily_stops: float


class RetrainRequest(BaseModel):
    force: bool = Field(False, description="Force retrain even if model exists")


class RetrainResponse(BaseModel):
    status: str
    message: str
    metrics: Optional[Dict] = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    data_available: bool
    google_api_configured: bool
    version: str = "1.0.0"
