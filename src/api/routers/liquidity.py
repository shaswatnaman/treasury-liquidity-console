"""Liquidity buffer endpoints — query pre-canned YAML scenarios."""

from __future__ import annotations

import logging
import pathlib

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException

from src.api.schemas import LiquidityRequest, LiquidityResponse
from src.config import get_settings
from src.forecasting import HoltWintersForecaster
from src.ingestion.loader import get_engine, load_balances
from src.stress import (
    LiquidAssetPortfolio,
    LiquidityBufferCalculator,
    MonteCarloStressEngine,
    StressScenario,
)

log = logging.getLogger(__name__)
router = APIRouter(prefix="/liquidity", tags=["Liquidity"])

PROJECT_ROOT = pathlib.Path(__file__).parents[3]


@router.post("/evaluate", response_model=LiquidityResponse)
def evaluate_liquidity(req: LiquidityRequest) -> LiquidityResponse:
    yaml_path = PROJECT_ROOT / req.scenario_yaml
    if not yaml_path.exists():
        raise HTTPException(status_code=404, detail=f"Scenario file not found: {yaml_path}")

    scenario = StressScenario.from_yaml(str(yaml_path))
    engine = get_engine()

    raw = load_balances(engine=engine)
    if raw.empty:
        raise HTTPException(status_code=404, detail="No balance data. Run ingestion first.")

    raw["recorded_date"] = pd.to_datetime(raw["recorded_date"])
    latest = raw.sort_values("recorded_date").groupby("segment").last()
    segment_balances = latest["balance_mm"].to_dict()

    agg = raw.groupby("recorded_date")["net_flow_mm"].sum().sort_index()
    series = pd.Series(agg.values, index=pd.DatetimeIndex(agg.index))
    try:
        model = HoltWintersForecaster()
        model.fit(series)
        forecast_result = model.predict(horizon=scenario.horizon_days)
        baseline_flow = forecast_result.point
    except Exception:
        baseline_flow = np.zeros(scenario.horizon_days)

    mc_engine = MonteCarloStressEngine(n_simulations=req.n_simulations)
    stress_result = mc_engine.run(
        scenario=scenario,
        baseline_forecast=baseline_flow,
        segment_balances=segment_balances,
    )

    settings = get_settings()
    calc = LiquidityBufferCalculator(threshold_days=settings.regulatory_coverage_days_threshold)
    coverage = calc.evaluate(stress_result)

    return LiquidityResponse(**coverage.as_dict())


@router.get("/scenarios", tags=["Liquidity"])
def list_scenarios() -> list[str]:
    """Return available pre-canned scenario YAML files."""
    return [str(p.relative_to(PROJECT_ROOT)) for p in (PROJECT_ROOT / "scenarios").glob("*.yaml")]
