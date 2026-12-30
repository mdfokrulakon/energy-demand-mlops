from datetime import datetime
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.features import MIN_HISTORY, forecast_next_day

app = FastAPI(title="Energy Demand Forecast API")
MODEL = Path("models/model.joblib")


class Request(BaseModel):
    start: datetime
    values: list[float] = Field(..., min_length=MIN_HISTORY, max_length=10_000,
                                description="Hourly demand in MW, oldest first")


@lru_cache
def get_model():
    if not MODEL.exists():
        raise HTTPException(503, "Model not trained")
    return joblib.load(MODEL)["model"]


@app.get("/health")
def health():
    return {"status": "ok", "model_ready": MODEL.exists()}


@app.post("/forecast")
def forecast(req: Request, model=Depends(get_model)):
    index = pd.date_range(req.start, periods=len(req.values), freq="h")
    result = forecast_next_day(model, pd.Series(req.values, index=index))
    return [{"time": t.isoformat(), "mw": round(float(v), 1)} for t, v in result.items()]
