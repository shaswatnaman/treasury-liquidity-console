"""Shared fixtures for the test suite."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.data import generate_dataset, SyntheticDepositGenerator
from src.stress.engine import StressScenario


@pytest.fixture(scope="session")
def small_dataset() -> pd.DataFrame:
    """~6 months of synthetic data across all segments — fast for unit tests."""
    return generate_dataset(
        start_date=date(2023, 1, 1),
        end_date=date(2023, 6, 30),
        seed=0,
    )


@pytest.fixture(scope="session")
def demand_series(small_dataset) -> pd.Series:
    df = small_dataset[small_dataset["segment"] == "demand_deposits"].copy()
    df["recorded_date"] = pd.to_datetime(df["recorded_date"])
    df = df.sort_values("recorded_date")
    return pd.Series(
        df["net_flow_mm"].values,
        index=pd.DatetimeIndex(df["recorded_date"]),
    )


@pytest.fixture
def baseline_scenario() -> StressScenario:
    return StressScenario(
        name="test_baseline",
        description="Unit-test baseline",
        horizon_days=10,
        segment_runoffs={
            "demand_deposits":   0.01,
            "savings":           0.005,
            "time_deposits":     0.005,
            "brokered_deposits": 0.02,
        },
        rate_shock_bps=0.0,
        runoff_correlation=0.5,
        runoff_vol=0.0,   # deterministic for math tests
    )


@pytest.fixture
def segment_balances() -> dict:
    return {
        "demand_deposits":   1_800.0,
        "savings":           1_500.0,
        "time_deposits":     1_200.0,
        "brokered_deposits": 600.0,
    }
