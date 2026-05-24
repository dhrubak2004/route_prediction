"""
Route Prediction API — FastAPI application.

Endpoints:
  POST /predict/daily   — Daily route optimization
  POST /predict/weekly  — Weekly schedule prediction
  POST /retrain         — Retrain ML model
  GET  /health          — Health check
  GET  /metrics         — Model performance metrics
  GET  /drivers         — List available drivers
  GET  /locations       — List available locations
"""

import os
import sys
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from api.schemas import (
    DailyPredictRequest, DailyPredictResponse,
    WeeklyPredictRequest, WeeklyPredictResponse,
    RetrainRequest, RetrainResponse,
    HealthResponse,
)
from api.predictor import predict_daily, predict_weekly, model_is_loaded, data_is_available
from api.google_maps import GOOGLE_MAPS_API_KEY
from model.train import train, load_metrics

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---- App lifecycle ----
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Train model on startup if not already trained."""
    if data_is_available() and not model_is_loaded():
        logger.info("Model not found — auto-training on startup...")
        try:
            train()
            logger.info("Model trained successfully.")
        except Exception as e:
            logger.warning(f"Auto-train failed: {e} — run POST /retrain manually")
    yield


app = FastAPI(
    title="Route Prediction API",
    description="AI-powered route optimization for field sales drivers",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- Health ----
@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    return HealthResponse(
        status="ok",
        model_loaded=model_is_loaded(),
        data_available=data_is_available(),
        google_api_configured=bool(GOOGLE_MAPS_API_KEY),
        version="1.0.0",
    )


# ---- Metrics ----
@app.get("/metrics", tags=["System"])
def get_metrics():
    """Return latest model training metrics."""
    return load_metrics() or {"message": "No metrics yet. Run POST /retrain first."}


# ---- Drivers & Locations ----
@app.get("/drivers", tags=["Data"])
def list_drivers():
    import pandas as pd
    path = "data/driver_profiles.csv"
    if not os.path.exists(path):
        raise HTTPException(404, "Driver data not found. Run data generation first.")
    df = pd.read_csv(path)
    return {"drivers": df["driver_id"].tolist(), "count": len(df)}


@app.get("/locations", tags=["Data"])
def list_locations():
    import pandas as pd
    path = "data/locations.csv"
    if not os.path.exists(path):
        raise HTTPException(404, "Location data not found. Run data generation first.")
    df = pd.read_csv(path)
    return {"locations": df.to_dict(orient="records"), "count": len(df)}


# ---- Daily Prediction ----
@app.post("/predict/daily", response_model=DailyPredictResponse, tags=["Prediction"])
def daily_prediction(req: DailyPredictRequest):
    """
    Predict the optimal visiting order for a driver's location list on a given date.

    - Optimizes route using K-Means clustering + 2-opt improvement
    - XGBoost predicts travel time and confidence score
    - Google Distance Matrix used for real traffic data if API key is set
    """
    if not data_is_available():
        raise HTTPException(503, "No data available. Run scripts/generate_data.py first.")

    try:
        result = predict_daily(req.driver_id, req.date, req.locations)
        return DailyPredictResponse(**result)
    except Exception as e:
        logger.exception("Daily prediction failed")
        raise HTTPException(500, f"Prediction error: {str(e)}")


# ---- Weekly Prediction ----
@app.post("/predict/weekly", response_model=WeeklyPredictResponse, tags=["Prediction"])
def weekly_prediction(req: WeeklyPredictRequest):
    """
    Predict weekly schedule for a driver based on historical patterns.

    Returns a day-by-day stop schedule with optimized route order per day.
    """
    if not data_is_available():
        raise HTTPException(503, "No data available. Run scripts/generate_data.py first.")

    try:
        result = predict_weekly(req.driver_id, req.week)
        return WeeklyPredictResponse(**result)
    except Exception as e:
        logger.exception("Weekly prediction failed")
        raise HTTPException(500, f"Prediction error: {str(e)}")


# ---- Retrain ----
_retrain_status = {"running": False, "last_result": None}

def _do_retrain():
    _retrain_status["running"] = True
    try:
        metrics = train()
        _retrain_status["last_result"] = {"status": "success", "metrics": metrics}
    except Exception as e:
        _retrain_status["last_result"] = {"status": "failed", "error": str(e)}
    finally:
        _retrain_status["running"] = False

@app.post("/retrain", response_model=RetrainResponse, tags=["Model"])
def retrain_model(req: RetrainRequest, background_tasks: BackgroundTasks):
    """
    Retrain the XGBoost model on available trip data.
    Runs asynchronously; check GET /metrics for updated results.
    """
    if _retrain_status["running"]:
        return RetrainResponse(status="running", message="Retrain already in progress.")

    if not data_is_available():
        raise HTTPException(503, "No training data available.")

    if model_is_loaded() and not req.force:
        return RetrainResponse(
            status="skipped",
            message="Model already trained. Set force=true to retrain.",
            metrics=load_metrics(),
        )

    background_tasks.add_task(_do_retrain)
    return RetrainResponse(status="started", message="Retraining started in background. Check GET /metrics soon.")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
