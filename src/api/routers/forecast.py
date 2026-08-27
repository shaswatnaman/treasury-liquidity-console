"""Forecast endpoints."""

from __future__ import annotations

import logging
from datetime import date

import pandas as pd
from fastapi import APIRouter, HTTPException

from src.api.schemas import ForecastPoint, ForecastRequest, ForecastResponse
from src.config import get_settings
from src.forecasting import (
    HoltWintersForecaster,
    LGBMQuantileForecaster,
    SARIMAForecaster,
    SeasonalNaiveForecaster,
)
from src.ingestion.loader import get_engine, load_balances

log = logging.getLogger(__name__)
router = APIRouter(prefix="/forecast", tags=["Forecast"])

_MODEL_REGISTRY = {
    "seasonal_naive": SeasonalNaiveForecaster,
    "holt_winters": HoltWintersForecaster,
    "sarima": SARIMAForecaster,
    "lgbm_quantile": LGBMQuantileForecaster,
}


@router.post("/", response_model=ForecastResponse)
def run_forecast(req: ForecastRequest) -> ForecastResponse:
    engine = get_engine()
    raw = load_balances(segment=req.segment, engine=engine)
    if raw.empty:
        raise HTTPException(status_code=404, detail="No data found for segment.")

    raw["recorded_date"] = pd.to_datetime(raw["recorded_date"])
    raw = raw.sort_values("recorded_date")

    if req.as_of_date:
        raw = raw[raw["recorded_date"].dt.date <= req.as_of_date]
        if raw.empty:
            raise HTTPException(status_code=404, detail="No data before as_of_date.")

    series = pd.Series(
        raw["net_flow_mm"].values,
        index=pd.DatetimeIndex(raw["recorded_date"]),
        name="net_flow_mm",
    )

    cls = _MODEL_REGISTRY[req.model_name]
    try:
        if req.model_name == "lgbm_quantile":
            forecaster = cls(segment=req.segment)
        else:
            forecaster = cls()
        forecaster.fit(series)
        result = forecaster.predict(horizon=req.horizon_days)
    except Exception as exc:
        log.exception("Forecast failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return ForecastResponse(
        segment=req.segment,
        model_name=req.model_name,
        origin_date=result.origin_date,
        horizon_days=req.horizon_days,
        forecast=[
            ForecastPoint(
                target_date=td,
                point_forecast=float(p),
                lower_80=float(l80),
                upper_80=float(u80),
                lower_95=float(l95),
                upper_95=float(u95),
            )
            for td, p, l80, u80, l95, u95 in zip(
                result.target_dates,
                result.point,
                result.lower_80,
                result.upper_80,
                result.lower_95,
                result.upper_95,
            )
        ],
    )
