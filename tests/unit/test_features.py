"""Unit tests for the feature engineering pipeline."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.data import generate_dataset
from src.features.pipeline import (
    FEATURE_COLS,
    attach_target,
    build_all_features,
    build_features_for_segment,
)


@pytest.fixture(scope="module")
def raw_df():
    return generate_dataset(date(2023, 1, 1), date(2023, 12, 31), seed=7)


def test_feature_columns_present(raw_df):
    seg_df = raw_df[raw_df["segment"] == "demand_deposits"].copy()
    feat = build_features_for_segment(
        seg_df.rename(columns={"date": "recorded_date"})
    )
    for col in FEATURE_COLS:
        assert col in feat.columns, f"Missing feature column: {col}"


def test_no_nan_in_lag1(raw_df):
    seg_df = raw_df[raw_df["segment"] == "savings"].copy()
    feat = build_features_for_segment(
        seg_df.rename(columns={"date": "recorded_date"})
    )
    # dropna(subset=["flow_lag_1"]) is applied in pipeline; none should remain
    assert feat["flow_lag_1"].isna().sum() == 0


def test_lag1_is_previous_flow(raw_df):
    seg_df = raw_df[raw_df["segment"] == "demand_deposits"].copy()
    seg_df = seg_df.rename(columns={"date": "recorded_date"})
    seg_df["recorded_date"] = pd.to_datetime(seg_df["recorded_date"])
    feat = build_features_for_segment(seg_df.sort_values("recorded_date").reset_index(drop=True))
    # lag_1 at position k should equal net_flow_mm at position k-1 of the raw series
    raw_sorted = seg_df.sort_values("recorded_date").reset_index(drop=True)
    for i in range(1, min(10, len(feat))):
        expected = raw_sorted["net_flow_mm"].iloc[i - 1]  # one step back in raw
        actual   = feat["flow_lag_1"].iloc[i - 1]         # feat drops first row (NaN lag)
        assert abs(actual - expected) < 1e-6, f"Lag-1 mismatch at index {i}"


def test_is_month_end_is_boolean(raw_df):
    seg_df = raw_df[raw_df["segment"] == "savings"].copy()
    feat = build_features_for_segment(
        seg_df.rename(columns={"date": "recorded_date"})
    )
    assert feat["is_month_end"].dtype == bool


def test_day_of_week_range(raw_df):
    feat = build_all_features(
        raw_df.rename(columns={"date": "recorded_date"})
    )
    assert feat["day_of_week"].between(0, 6).all()


def test_build_all_features_covers_all_segments(raw_df):
    feat = build_all_features(raw_df.rename(columns={"date": "recorded_date"}))
    assert set(feat["segment"].unique()) == set(raw_df["segment"].unique())


def test_rolling_mean5_is_smooth(raw_df):
    seg_df = raw_df[raw_df["segment"] == "brokered_deposits"].copy()
    feat = build_features_for_segment(
        seg_df.rename(columns={"date": "recorded_date"})
    )
    # Rolling mean should have smaller std than raw flow
    assert feat["roll_mean_5"].std() <= seg_df["net_flow_mm"].std() * 1.1
