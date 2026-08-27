"""Stress scenario endpoints."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException

from src.api.schemas import ScenarioRunRequest, ScenarioRunResponse
from src.forecasting import HoltWintersForecaster
from src.ingestion.loader import get_engine, load_balances
from src.stress import (
    LiquidAssetPortfolio,
    LiquidityBufferCalculator,
    MonteCarloStressEngine,
    StressScenario,
)

log = logging.getLogger(__name__)
router = APIRouter(prefix="/stress", tags=["Stress"])


def _get_segment_balances(engine) -> dict[str, float]:
    raw = load_balances(engine=engine)
    if raw.empty:
        return {}
    raw["recorded_date"] = pd.to_datetime(raw["recorded_date"])
    latest = raw.sort_values("recorded_date").groupby("segment").last()
    return latest["balance_mm"].to_dict()


def _get_baseline_forecast(segment: str, horizon: int, engine) -> np.ndarray:
    """Aggregate-level baseline forecast used as the stressed path foundation."""
    raw = load_balances(engine=engine)
    raw["recorded_date"] = pd.to_datetime(raw["recorded_date"])
    agg = raw.groupby("recorded_date")["net_flow_mm"].sum().sort_index()
    series = pd.Series(agg.values, index=pd.DatetimeIndex(agg.index))
    try:
        model = HoltWintersForecaster()
        model.fit(series)
        result = model.predict(horizon=horizon)
        return result.point
    except Exception:
        return np.zeros(horizon)


@router.post("/run", response_model=ScenarioRunResponse)
def run_scenario(req: ScenarioRunRequest) -> ScenarioRunResponse:
    engine = get_engine()

    scenario = StressScenario(
        name=req.scenario_name,
        description=req.description,
        horizon_days=req.horizon_days,
        segment_runoffs={
            "demand_deposits":   req.segment_runoffs.demand_deposits,
            "savings":           req.segment_runoffs.savings,
            "time_deposits":     req.segment_runoffs.time_deposits,
            "brokered_deposits": req.segment_runoffs.brokered_deposits,
        },
        rate_shock_bps=req.rate_shock_bps,
        runoff_correlation=req.runoff_correlation,
        runoff_vol=req.runoff_vol,
        phase_schedule=[p.model_dump() for p in req.phase_schedule],
    )

    portfolio_kwargs = {}
    if req.cash_reserves_mm is not None:
        portfolio_kwargs["cash_reserves_mm"] = req.cash_reserves_mm
    if req.tier2a_hqla_mm is not None:
        portfolio_kwargs["tier2a_hqla_mm"] = req.tier2a_hqla_mm
    if req.tier2b_hqla_mm is not None:
        portfolio_kwargs["tier2b_hqla_mm"] = req.tier2b_hqla_mm
    portfolio = LiquidAssetPortfolio(**portfolio_kwargs)

    segment_balances = _get_segment_balances(engine)
    baseline_flow = _get_baseline_forecast("all", req.horizon_days, engine)

    try:
        mc_engine = MonteCarloStressEngine(n_simulations=req.n_simulations)
        stress_result = mc_engine.run(
            scenario=scenario,
            baseline_forecast=baseline_flow,
            segment_balances=segment_balances,
            horizon_days=req.horizon_days,
        )
    except Exception as exc:
        log.exception("Stress engine failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    from src.config import get_settings
    calc = LiquidityBufferCalculator(
        portfolio=portfolio,
        threshold_days=get_settings().regulatory_coverage_days_threshold,
    )
    coverage = calc.evaluate(stress_result)

    return ScenarioRunResponse(
        **coverage.as_dict(),
        baseline_model_used="holt_winters",
    )
