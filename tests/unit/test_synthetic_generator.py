"""Unit tests for the synthetic data generator."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.data import SyntheticDepositGenerator, aggregate_net_position, generate_dataset
from src.data.synthetic_generator import SEGMENT_PARAMS


def test_generate_returns_all_segments():
    df = generate_dataset(date(2023, 1, 1), date(2023, 3, 31), seed=1)
    expected = {p.name for p in SEGMENT_PARAMS}
    assert set(df["segment"].unique()) == expected


def test_generate_has_correct_columns():
    df = generate_dataset(date(2023, 1, 1), date(2023, 1, 31), seed=2)
    assert {"date", "segment", "balance_mm", "net_flow_mm", "rate_pct"}.issubset(df.columns)


def test_balance_stays_positive():
    df = generate_dataset(date(2023, 1, 1), date(2023, 12, 31), seed=3)
    assert (df["balance_mm"] > 0).all(), "All balances must remain positive."


def test_net_flow_is_balance_diff():
    """net_flow_mm should equal first-difference of balance within each segment."""
    df = generate_dataset(date(2023, 1, 1), date(2023, 6, 30), seed=4)
    for seg in df["segment"].unique():
        sub = df[df["segment"] == seg].sort_values("date").reset_index(drop=True)
        expected_flows = sub["balance_mm"].diff().fillna(sub["net_flow_mm"].iloc[0])
        # First row uses prepend=balance[0] so flow[0] = 0
        np.testing.assert_allclose(
            sub["net_flow_mm"].values[1:],
            sub["balance_mm"].diff().values[1:],
            rtol=1e-4,
        )


def test_reproducibility():
    df1 = generate_dataset(date(2023, 1, 1), date(2023, 3, 31), seed=99)
    df2 = generate_dataset(date(2023, 1, 1), date(2023, 3, 31), seed=99)
    pd.testing.assert_frame_equal(df1, df2)


def test_different_seeds_differ():
    df1 = generate_dataset(date(2023, 1, 1), date(2023, 3, 31), seed=10)
    df2 = generate_dataset(date(2023, 1, 1), date(2023, 3, 31), seed=11)
    # Net flows should differ across seeds
    assert not df1["net_flow_mm"].equals(df2["net_flow_mm"])


def test_aggregate_net_position():
    df = generate_dataset(date(2023, 1, 1), date(2023, 3, 31), seed=5)
    agg = aggregate_net_position(df)
    assert "total_balance_mm" in agg.columns
    assert "total_net_flow_mm" in agg.columns
    # Total balance should equal sum of segment balances on each date
    total = df.groupby("date")["balance_mm"].sum().values
    np.testing.assert_allclose(agg["total_balance_mm"].values, total, rtol=1e-6)


def test_rate_path_stays_bounded():
    df = generate_dataset(date(2021, 1, 1), date(2024, 12, 31), seed=6)
    assert (df["rate_pct"] >= 0).all()
    assert (df["rate_pct"] <= 10).all()
