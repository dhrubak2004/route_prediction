# Route Prediction System

AI-powered route optimization for field sales drivers — predicts optimal visit order, estimated travel time, and weekly schedules from historical trip data.

---

## Problem

Field sales drivers manually plan routes daily, leading to extra fuel costs, wasted time, missed visits, and uneven workloads.

## Solution

A lightweight ML system that:
- Learns patterns from 1000+ historical trip records
- Recommends optimized daily visit order
- Generates weekly schedule based on past behavior
- Exposes predictions via REST API
- Integrates with Google Maps APIs for real traffic data

---

## Model Architecture

### Why XGBoost + 2-opt Heuristic?

| Component | Role |
|-----------|------|
| **K-Means clustering** | Groups nearby stops into geographic zones |
| **Nearest-Neighbor heuristic** | Builds initial route quickly |
| **2-opt local search** | Improves route by swapping edges |
| **XGBoost (efficiency model)** | Predicts route efficiency score (0–1) from features |
| **XGBoost (time model)** | Predicts total trip duration in minutes |

**Justification:** XGBoost handles tabular features well, is fast to train (~seconds), and works excellently with the engineered features. Pure sequence modeling (LSTM/Transformer) would need far more data for meaningful gains at this scale. The 2-opt optimizer provides mathematically sound route ordering.

### Features Used

| Category | Features |
|----------|----------|
| **Time** | Day of week, hour, weekend flag, month, peak/off-peak |
| **Route** | Total distance, stop count, distance per stop, route density |
| **Driver** | Average speed, efficiency score, speed/efficiency ratio |
| **Location** | Store density, region, traffic category |

---

## Project Structure

```
route_prediction/
├── data/                    # Generated datasets + API cache
├── notebooks/
│   └── eda_and_model.ipynb  # EDA, training walkthrough, visualizations
├── model/
│   ├── features.py          # Feature engineering pipeline
│   ├── optimizer.py         # K-Means + 2-opt route optimizer
│   └── train.py             # XGBoost training + inference
├── api/
│   ├── main.py              # FastAPI application
│   ├── schemas.py           # Pydantic request/response models
│   ├── predictor.py         # Daily & weekly prediction logic
│   └── google_maps.py       # Google Maps/Places API integration
├── scripts/
│   └── generate_data.py     # Synthetic data generator
├── tests/
│   └── test_route_prediction.py
├── .env.example
├── .gitignore
├── dockerfile
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/your-username/route-prediction.git
cd route-prediction
pip install -r requirements.txt
```

### 2. Configure Google API (optional)

```bash
cp .env.example .env
# Edit .env and add your GOOGLE_MAPS_API_KEY
```

The system works without a Google API key using haversine-based distance estimates. With a key, it uses real traffic data via Distance Matrix API.

### 3. Generate Data

```bash
python scripts/generate_data.py
```

Output:
- `data/trip_records.csv` — 1000+ trip records, 12 drivers, 55 locations
- `data/route_features.csv` — aggregated route-level features
- `data/locations.csv` — store metadata
- `data/driver_profiles.csv` — per-driver stats

### 4. Train Model

```bash
python model/train.py
```

### 5. Start API

```bash
uvicorn api.main:app --reload
```

API docs available at: http://localhost:8000/docs

---

## API Reference

### `GET /health`

```json
{
  "status": "ok",
  "model_loaded": true,
  "data_available": true,
  "google_api_configured": false,
  "version": "1.0.0"
}
```

### `POST /predict/daily`

Request:
```json
{
  "driver_id": "D01",
  "date": "2026-05-20",
  "locations": ["S01", "S02", "S03", "S04"]
}
```

Response:
```json
{
  "driver_id": "D01",
  "date": "2026-05-20",
  "recommended_route": ["S03", "S01", "S04", "S02"],
  "predicted_time": "3.2 hours",
  "confidence": 0.87,
  "total_distance_km": 18.4,
  "route_score": 0.82,
  "traffic_note": "Traffic at 9:00 is estimated as moderate",
  "google_api_used": false
}
```

### `POST /predict/weekly`

Request:
```json
{
  "driver_id": "D01",
  "week": "2026-W20"
}
```

Response:
```json
{
  "driver_id": "D01",
  "week": "2026-W20",
  "schedule": {
    "monday": ["S12", "S05", "S31"],
    "tuesday": ["S08", "S22"],
    "wednesday": ["S17", "S04", "S09"],
    "thursday": ["S33", "S11"],
    "friday": ["S02", "S27", "S14"],
    "saturday": ["S06"]
  },
  "weekly_distance": "142.3km",
  "total_stops": 16,
  "avg_daily_stops": 2.7
}
```

### `POST /retrain`

```json
{ "force": false }
```

Response:
```json
{
  "status": "started",
  "message": "Retraining started in background. Check GET /metrics soon."
}
```

### `GET /metrics`

Returns XGBoost model evaluation metrics:
```json
{
  "efficiency_mae": 0.042,
  "efficiency_r2": 0.89,
  "time_mae_min": 8.3,
  "time_r2": 0.91,
  "train_samples": 2400,
  "test_samples": 600
}
```

### `GET /drivers` / `GET /locations`

Returns available driver IDs and store locations respectively.

---

## Google API Integration

| API | Usage |
|-----|-------|
| Distance Matrix API | Real travel times between stops with traffic |
| Routes API | Detailed route with turn-by-turn info |
| Places Nearby Search | Find stores near a coordinate |
| Place Details | Store hours, ratings, address |
| Geocoding | Convert address strings to coordinates |

All Google API responses are **cached to disk** (`data/api_cache/`) to minimize quota usage.

---

## Docker

```bash
# Build (generates data + trains model inside container)
docker build -t route-prediction .

# Run
docker run -p 8000:8000 -e GOOGLE_MAPS_API_KEY=your_key route-prediction

# With .env file
docker run -p 8000:8000 --env-file .env route-prediction
```

---

## Testing

```bash
pytest tests/ -v
```

Tests cover:
- Haversine distance calculation
- Distance matrix correctness
- Nearest-neighbor + 2-opt route improvement
- Route optimizer output validation
- Feature engineering pipeline
- Pydantic schema validation

---

## Evaluation Coverage

| Criterion | Implementation |
|-----------|----------------|
| Code quality | Typed, modular, docstrings, separation of concerns |
| Google API integration | Distance Matrix, Routes, Places, Geocoding + caching |
| Feature engineering | Time, route, driver, location features |
| Model approach | XGBoost (justified) + K-Means + 2-opt |
| API implementation | FastAPI, 4 mandatory endpoints + 3 bonus |
| Documentation | README, inline docs, OpenAPI at /docs |
| Scalability | Background retrain, file cache, DB-ready structure |
| Bonus — Docker | ✅ dockerfile included |
| Bonus — Unit tests | ✅ pytest suite |
| Bonus — API caching | ✅ disk-based Google API cache |
| Bonus — Confidence score | ✅ route_score + confidence fields |
| Bonus — ETA prediction | ✅ XGBoost time model |
