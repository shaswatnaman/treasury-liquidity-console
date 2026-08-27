"""
Integration test: runs the full pipeline on a small in-memory fixture.

Does NOT require a running Postgres — uses SQLite via SQLAlchemy for speed.
The test validates the end-to-end flow:
  generate → feature build → forecaster fit/predict → stress engine → coverage

This is not a DB integration test (DB tests are run separately with --db flag);
it verifies that all components compose correctly with real data.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.data import generate_dataset, aggregate_net_position
from src.features.pipeline import build_all_features, attach_target, FEATURE_COLS
from src.forecasting import HoltWintersForecaster, SeasonalNaiveForecaster
from src.forecasting.base import mape
from src.stress.engine import MonteCarloStressEngine, StressScenario
from src.stress.liquidity_buffer import LiquidAssetPortfolio, LiquidityBufferCalculator


@pytest.fixture(scope="module")
def pipeline_data():
    """Generate 18 months of data — enough for a few backtest folds."""
    return generate_dataset(date(2022, 7, 1), date(2023, 12, 31), seed=42)


def test_full_pipeline_generates_data(pipeline_data):
    assert len(pipeline_data) > 0
    assert pipeline_data["segment"].nunique() == 4


def test_feature_pipeline_runs(pipeline_data):
    renamed = pipeline_data.rename(columns={"date": "recorded_date"})
    features = build_all_features(renamed)
    assert not features.empty
    for col in FEATURE_COLS:
        assert col in features.columns


def test_forecaster_fits_on_pipeline_data(pipeline_data):
    seg = pipeline_data[pipeline_data["segment"] == "savings"].copy()
    seg["date"] = pd.to_datetime(seg["date"])
    seg = seg.sort_values("date")
    series = pd.Series(seg["net_flow_mm"].values, index=pd.DatetimeIndex(seg["date"]))

    model = HoltWintersForecaster()
    model.fit(series)
    result = model.predict(horizon=30)

    assert len(result.point) == 30
    assert result.point.dtype == float
    assert (result.lower_80 <= result.upper_80).all()


def test_backtest_produces_positive_folds(pipeline_data):
    seg = pipeline_data[pipeline_data["segment"] == "demand_deposits"].copy()
    seg["date"] = pd.to_datetime(seg["date"])
    series = pd.Series(
        seg["net_flow_mm"].values,
        index=pd.DatetimeIndex(seg.sort_values("date")["date"]),
    )
    model = SeasonalNaiveForecaster()
    report = model.backtest(series, initial_train=100, step=40, horizon=10)
    assert len(report.records) >= 1, "Should produce at least one backtest fold."


def test_stress_engine_integrates_with_forecast(pipeline_data):
    """End-to-end: forecast → stress → coverage."""
    agg = aggregate_net_position(pipeline_data)
    agg["date"] = pd.to_datetime(agg["date"])
    agg = agg.sort_values("date")
    series = pd.Series(
        agg["total_net_flow_mm"].values,
        index=pd.DatetimeIndex(agg["date"]),
    )

    model = HoltWintersForecaster()
    model.fit(series)
    forecast_result = model.predict(horizon=20)

    scenario = StressScenario(
        name="integration_test",
        description="",
        horizon_days=20,
        segment_runoffs={
            "demand_deposits":   0.005,
            "savings":           0.003,
            "time_deposits":     0.002,
            "brokered_deposits": 0.015,
        },
        rate_shock_bps=50.0,
        runoff_correlation=0.4,
        runoff_vol=0.15,
    )

    balances = {
        "demand_deposits":   1_800.0,
        "savings":           1_500.0,
        "time_deposits":     1_200.0,
        "brokered_deposits": 600.0,
    }

    engine = MonteCarloStressEngine(n_simulations=200, seed=0)
    stress_result = engine.run(
        scenario=scenario,
        baseline_forecast=forecast_result.point,
        segment_balances=balances,
    )

    assert stress_result.outflow_paths.shape == (200, 20)

    portfolio = LiquidAssetPortfolio(
        cash_reserves_mm=800.0, tier2a_hqla_mm=600.0, tier2b_hqla_mm=200.0
    )
    calc = LiquidityBufferCalculator(portfolio=portfolio, threshold_days=20)
    coverage = calc.evaluate(stress_result)

    # Coverage should be a finite positive number
    assert coverage.days_p50 >= 0
    assert coverage.available_hqla_mm > 0
    # days_p05 <= days_p50 <= days_p95
    assert coverage.days_p05 <= coverage.days_p50 + 1e-9
    assert coverage.days_p50 <= coverage.days_p95 + 1e-9


def test_backtest_report_summary_has_all_metrics(pipeline_data):
    seg = pipeline_data[pipeline_data["segment"] == "time_deposits"].copy()
    seg["date"] = pd.to_datetime(seg["date"])
    series = pd.Series(
        seg["net_flow_mm"].values,
        index=pd.DatetimeIndex(seg.sort_values("date")["date"]),
    )
    model = SeasonalNaiveForecaster()
    report = model.backtest(series, initial_train=80, step=30, horizon=10)
    if report.records:
        summary = report.summary()
        assert "mape" in summary.columns
        assert "rmse" in summary.columns
        assert "pinball_loss_80" in summary.columns
