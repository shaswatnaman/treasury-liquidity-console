"""Pydantic v2 request/response schemas for the FastAPI service."""

from __future__ import annotations

from datetime import date
from typing import Optional

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Forecast
# ---------------------------------------------------------------------------

class ForecastRequest(BaseModel):
    segment: str = Field("demand_deposits", description="Deposit segment to forecast")
    horizon_days: int = Field(30, ge=1, le=90)
    model_name: str = Field(
        "holt_winters",
        description="One of: seasonal_naive, holt_winters, sarima, lgbm_quantile",
    )
    as_of_date: Optional[date] = Field(None, description="Origin date; defaults to latest in DB")

    @field_validator("segment")
    @classmethod
    def valid_segment(cls, v: str) -> str:
        allowed = {"demand_deposits", "savings", "time_deposits", "brokered_deposits"}
        if v not in allowed:
            raise ValueError(f"segment must be one of {allowed}")
        return v

    @field_validator("model_name")
    @classmethod
    def valid_model(cls, v: str) -> str:
        allowed = {"seasonal_naive", "holt_winters", "sarima", "lgbm_quantile"}
        if v not in allowed:
            raise ValueError(f"model_name must be one of {allowed}")
        return v


class ForecastPoint(BaseModel):
    target_date: date
    point_forecast: float
    lower_80: float
    upper_80: float
    lower_95: float
    upper_95: float


class ForecastResponse(BaseModel):
    segment: str
    model_name: str
    origin_date: date
    horizon_days: int
    forecast: list[ForecastPoint]


# ---------------------------------------------------------------------------
# Stress / scenario
# ---------------------------------------------------------------------------

class SegmentRunoffs(BaseModel):
    demand_deposits: float = Field(0.010, ge=0.0, le=1.0)
    savings: float = Field(0.008, ge=0.0, le=1.0)
    time_deposits: float = Field(0.015, ge=0.0, le=1.0)
    brokered_deposits: float = Field(0.030, ge=0.0, le=1.0)


class PhaseSpec(BaseModel):
    day_start: int
    day_end: int
    multiplier: float = Field(ge=0.0, le=5.0)


class ScenarioRunRequest(BaseModel):
    scenario_name: str = Field("custom", description="Name tag for this run")
    description: str = ""
    horizon_days: int = Field(30, ge=1, le=90)
    segment_runoffs: SegmentRunoffs = Field(default_factory=SegmentRunoffs)
    rate_shock_bps: float = Field(0.0, ge=-500.0, le=500.0)
    runoff_correlation: float = Field(0.50, ge=-1.0, le=1.0)
    runoff_vol: float = Field(0.20, ge=0.0, le=1.0)
    phase_schedule: list[PhaseSpec] = Field(default_factory=list)
    n_simulations: int = Field(1000, ge=100, le=10_000)
    # Liquid asset portfolio override (optional)
    cash_reserves_mm: Optional[float] = None
    tier2a_hqla_mm: Optional[float] = None
    tier2b_hqla_mm: Optional[float] = None


class ScenarioRunResponse(BaseModel):
    scenario_name: str
    horizon_days: int
    available_hqla_mm: float
    days_p05: float
    days_p50: float
    days_p95: float
    threshold_days: int
    passes_threshold: bool
    buffer_at_threshold_mm: float
    baseline_model_used: str


# ---------------------------------------------------------------------------
# Liquidity buffer direct query
# ---------------------------------------------------------------------------

class LiquidityRequest(BaseModel):
    scenario_yaml: str = Field(
        "scenarios/baseline.yaml",
        description="Path to a YAML scenario file relative to project root",
    )
    n_simulations: int = Field(1000, ge=100, le=10_000)


class LiquidityResponse(BaseModel):
    scenario_name: str
    available_hqla_mm: float
    days_p05: float
    days_p50: float
    days_p95: float
    threshold_days: int
    passes_threshold: bool
    buffer_at_threshold_mm: float


# ---------------------------------------------------------------------------
# Backtest summary
# ---------------------------------------------------------------------------

class BacktestSummaryRow(BaseModel):
    model_name: str
    segment: str
    mean_mape: float
    mean_rmse: float
    mean_pinball_80: float


class BacktestSummaryResponse(BaseModel):
    rows: list[BacktestSummaryRow]


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    db_connected: bool
    data_rows: int
