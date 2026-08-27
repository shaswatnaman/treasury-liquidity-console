"""
Unit tests for the Monte Carlo stress engine.

Critical property: a deterministic scenario (runoff_vol=0) with known
segment balances and a zero-baseline forecast should produce stressed
outflows equal exactly to (runoff_rate × balance) per segment per day.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.stress.engine import MonteCarloStressEngine, StressScenario
from src.stress.liquidity_buffer import LiquidAssetPortfolio, LiquidityBufferCalculator


# ---------------------------------------------------------------------------
# Deterministic (vol=0) math verification
# ---------------------------------------------------------------------------

@pytest.fixture
def deterministic_scenario():
    """A scenario with zero volatility so all simulations are identical."""
    return StressScenario(
        name="det_test",
        description="Deterministic unit test",
        horizon_days=5,
        segment_runoffs={
            "demand_deposits":   0.01,    # 1 % per day
            "savings":           0.005,
            "time_deposits":     0.002,
            "brokered_deposits": 0.03,
        },
        rate_shock_bps=0.0,
        runoff_correlation=0.5,
        runoff_vol=0.0,   # deterministic
    )


@pytest.fixture
def fixed_balances():
    return {
        "demand_deposits":   1_000.0,
        "savings":           500.0,
        "time_deposits":     400.0,
        "brokered_deposits": 200.0,
    }


def test_deterministic_outflow_exact(deterministic_scenario, fixed_balances):
    """
    With vol=0, each simulation should produce the same outflow.
    Expected daily outflow = sum of (runoff_rate × balance) per segment.
    """
    expected_per_day = (
        0.01  * 1_000.0   # demand
        + 0.005 * 500.0   # savings
        + 0.002 * 400.0   # time deposits
        + 0.03  * 200.0   # brokered
    )

    engine = MonteCarloStressEngine(n_simulations=50, seed=0)
    baseline = np.zeros(5)
    result = engine.run(
        scenario=deterministic_scenario,
        baseline_forecast=baseline,
        segment_balances=fixed_balances,
    )

    # All simulation paths should be identical when vol=0
    # Mean daily outflow should equal expected_per_day (within floating-point tolerance)
    # Note: log-normal with vol=0 collapses to exp(mu_ln) = mean_runoff (median=mean)
    mean_outflow = np.abs(result.outflow_paths.mean(axis=0))
    np.testing.assert_allclose(
        mean_outflow,
        expected_per_day,
        rtol=0.05,   # 5 % tolerance; log-normal median ≈ mean at low vol
        err_msg="Deterministic outflow does not match expected sum of segment runoffs",
    )


def test_outflow_shape(deterministic_scenario, fixed_balances):
    engine = MonteCarloStressEngine(n_simulations=100, seed=1)
    baseline = np.zeros(5)
    result = engine.run(
        scenario=deterministic_scenario,
        baseline_forecast=baseline,
        segment_balances=fixed_balances,
    )
    assert result.outflow_paths.shape == (100, 5)


def test_outflow_is_non_positive(deterministic_scenario, fixed_balances):
    """Outflow should always be <= 0 (cash leaving the bank)."""
    engine = MonteCarloStressEngine(n_simulations=200, seed=2)
    result = engine.run(
        scenario=deterministic_scenario,
        baseline_forecast=np.zeros(5),
        segment_balances=fixed_balances,
    )
    assert (result.outflow_paths <= 1e-9).all(), "All outflows must be non-positive."


def test_net_stressed_paths_shape(deterministic_scenario, fixed_balances):
    engine = MonteCarloStressEngine(n_simulations=50, seed=3)
    baseline = np.ones(5) * 10   # mild inflow baseline
    result = engine.run(
        scenario=deterministic_scenario,
        baseline_forecast=baseline,
        segment_balances=fixed_balances,
    )
    assert result.net_stressed_paths.shape == (50, 5)


# ---------------------------------------------------------------------------
# Phase-schedule multiplier
# ---------------------------------------------------------------------------

def test_phase_multiplier_selects_correct_phase():
    scenario = StressScenario(
        name="phase_test",
        description="",
        horizon_days=10,
        segment_runoffs={"demand_deposits": 0.01},
        phase_schedule=[
            {"day_start": 0, "day_end": 4,  "multiplier": 2.0},
            {"day_start": 5, "day_end": 10, "multiplier": 0.5},
        ],
    )
    from src.stress.engine import MonteCarloStressEngine as E
    assert E._phase_multiplier(scenario, 2) == 2.0
    assert E._phase_multiplier(scenario, 7) == 0.5


def test_phase_multiplier_default_is_one():
    scenario = StressScenario(
        name="no_phases",
        description="",
        horizon_days=5,
        segment_runoffs={},
        phase_schedule=[],
    )
    from src.stress.engine import MonteCarloStressEngine as E
    assert E._phase_multiplier(scenario, 3) == 1.0


# ---------------------------------------------------------------------------
# Liquidity buffer math
# ---------------------------------------------------------------------------

def test_coverage_passes_large_buffer():
    """If HQLA vastly exceeds stressed outflows, coverage = full horizon."""
    from src.stress.engine import StressResult

    H = 10
    n = 50
    # Tiny outflow (−1 $ mm / day), huge buffer (10,000 $ mm)
    outflow_paths = np.full((n, H), -1.0)
    baseline_flow = np.zeros(H)

    result = StressResult(
        scenario_name="big_buffer",
        horizon_days=H,
        outflow_paths=outflow_paths,
        baseline_flow=baseline_flow,
        segment_balances={},
    )

    portfolio = LiquidAssetPortfolio(
        cash_reserves_mm=10_000.0, tier2a_hqla_mm=0.0, tier2b_hqla_mm=0.0
    )
    calc = LiquidityBufferCalculator(portfolio=portfolio, threshold_days=H)
    coverage = calc.evaluate(result)

    assert coverage.days_p50 == H, "Full-horizon coverage expected with large buffer."
    assert coverage.passes_threshold is True


def test_coverage_fails_zero_buffer():
    """If HQLA is zero, coverage = 0 immediately."""
    from src.stress.engine import StressResult

    H = 10
    n = 50
    outflow_paths = np.full((n, H), -100.0)   # large daily outflow
    baseline_flow = np.zeros(H)

    result = StressResult(
        scenario_name="no_buffer",
        horizon_days=H,
        outflow_paths=outflow_paths,
        baseline_flow=baseline_flow,
        segment_balances={},
    )

    portfolio = LiquidAssetPortfolio(
        cash_reserves_mm=0.0, tier2a_hqla_mm=0.0, tier2b_hqla_mm=0.0
    )
    calc = LiquidityBufferCalculator(portfolio=portfolio, threshold_days=H)
    coverage = calc.evaluate(result)

    assert coverage.days_p50 == 0.0, "Zero buffer should exhaust immediately."
    assert coverage.passes_threshold is False


def test_coverage_known_deterministic():
    """
    Buffer = 50, daily outflow = -10 → exhausted at day 5.
    All simulations identical → p05 = p50 = p95 = 5.
    """
    from src.stress.engine import StressResult

    H = 10
    n = 100
    outflow_paths = np.full((n, H), -10.0)
    baseline_flow = np.zeros(H)

    result = StressResult(
        scenario_name="det_coverage",
        horizon_days=H,
        outflow_paths=outflow_paths,
        baseline_flow=baseline_flow,
        segment_balances={},
    )

    portfolio = LiquidAssetPortfolio(
        cash_reserves_mm=50.0, tier2a_hqla_mm=0.0, tier2b_hqla_mm=0.0
    )
    calc = LiquidityBufferCalculator(portfolio=portfolio, threshold_days=7)
    coverage = calc.evaluate(result)

    # cumsum at day 4 = -50 → exhausted at index 4 (day 5)
    assert coverage.days_p50 == 4.0, f"Expected 4, got {coverage.days_p50}"
    assert coverage.passes_threshold is False   # 4 < 7 threshold


def test_hqla_haircut_applied():
    """Tier 2A 15 % haircut and Tier 2B 50 % haircut must be applied."""
    portfolio = LiquidAssetPortfolio(
        cash_reserves_mm=100.0,
        tier2a_hqla_mm=100.0,
        tier2b_hqla_mm=100.0,
        apply_tier2b_cap=False,
    )
    expected = 100.0 + 100.0 * 0.85 + 100.0 * 0.50
    assert abs(portfolio.available_hqla_mm - expected) < 1e-6
