"""
Feature engineering pipeline.

Produces lag, rolling-statistic, calendar, and rate-sensitivity features
from raw daily_balances data. Output is written to daily_features table
and also returned as a DataFrame for in-process use (backtesting, API).

Design note: all features are computed per-segment independently so that
the same pipeline works for per-segment forecasters and for the aggregated
net-position model.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Optional

import holidays
import numpy as np
import pandas as pd
from sqlalchemy import text

from src.ingestion.loader import get_engine, load_balances

log = logging.getLogger(__name__)

US_HOLIDAYS: set = set(holidays.US(years=range(2018, 2030)))


# ---------------------------------------------------------------------------
# Calendar helpers
# ---------------------------------------------------------------------------

def _is_payroll(day_of_month: pd.Series, day_of_week: pd.Series) -> pd.Series:
    """Proxy: 1st and 15th of each month (adjusted to business day)."""
    return (day_of_month.isin([1, 2, 15, 16])).astype(int)


def _is_month_end(dates: pd.Series) -> pd.Series:
    return (dates + pd.offsets.BDay(1)).dt.month.ne(dates.dt.month).astype(int)


def _is_quarter_end(dates: pd.Series) -> pd.Series:
    return (dates.dt.month.isin([3, 6, 9, 12]) & _is_month_end(dates).astype(bool)).astype(int)


def _is_holiday_adjacent(dates: pd.Series) -> pd.Series:
    """1 if the day before or after is a US federal holiday."""
    result = pd.Series(0, index=dates.index)
    for i, d in enumerate(dates.dt.date):
        prev_d = pd.Timestamp(d) - pd.Timedelta(days=1)
        next_d = pd.Timestamp(d) + pd.Timedelta(days=1)
        if prev_d.date() in US_HOLIDAYS or next_d.date() in US_HOLIDAYS:
            result.iloc[i] = 1
    return result


# ---------------------------------------------------------------------------
# Core feature builder (operates on a single-segment DataFrame)
# ---------------------------------------------------------------------------

def build_features_for_segment(df: pd.DataFrame) -> pd.DataFrame:
    """
    Input df must have columns: recorded_date, segment, net_flow_mm, rate_pct
    sorted ascending by recorded_date.
    """
    df = df.copy().sort_values("recorded_date").reset_index(drop=True)
    dates = pd.to_datetime(df["recorded_date"])
    flow = df["net_flow_mm"]

    feats = pd.DataFrame(index=df.index)
    feats["recorded_date"] = df["recorded_date"]
    feats["segment"] = df["segment"]

    # --- Lag features
    feats["flow_lag_1"]  = flow.shift(1)
    feats["flow_lag_5"]  = flow.shift(5)
    feats["flow_lag_10"] = flow.shift(10)
    feats["flow_lag_21"] = flow.shift(21)

    # --- Rolling statistics (expanding window first 5/21 days)
    feats["roll_mean_5"]  = flow.shift(1).rolling(5,  min_periods=1).mean()
    feats["roll_std_5"]   = flow.shift(1).rolling(5,  min_periods=2).std().fillna(0)
    feats["roll_mean_21"] = flow.shift(1).rolling(21, min_periods=1).mean()
    feats["roll_std_21"]  = flow.shift(1).rolling(21, min_periods=2).std().fillna(0)

    # --- Calendar
    feats["day_of_week"]    = dates.dt.dayofweek.astype(int)
    feats["day_of_month"]   = dates.dt.day.astype(int)
    feats["is_month_end"]   = _is_month_end(dates).astype(bool)
    feats["is_payroll_day"] = _is_payroll(dates.dt.day, dates.dt.dayofweek).astype(bool)
    feats["is_quarter_end"] = _is_quarter_end(dates).astype(bool)
    feats["is_holiday_adj"] = _is_holiday_adjacent(dates).astype(bool)

    # --- Rate features
    feats["rate_pct"]      = df["rate_pct"]
    feats["rate_delta_21"] = df["rate_pct"] - df["rate_pct"].shift(21)

    return feats.dropna(subset=["flow_lag_1"])   # drop rows where we lack history


def build_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build features for every segment in df."""
    frames = []
    for seg in df["segment"].unique():
        seg_df = df[df["segment"] == seg].copy()
        frames.append(build_features_for_segment(seg_df))
    return pd.concat(frames, ignore_index=True).sort_values(["recorded_date", "segment"])


# ---------------------------------------------------------------------------
# Feature targets — the thing we're forecasting (next-day net_flow_mm)
# ---------------------------------------------------------------------------

def attach_target(feature_df: pd.DataFrame, raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Attach the forward-looking target (next business-day net_flow_mm)
    to the feature DataFrame.
    """
    target = (
        raw_df[["recorded_date", "segment", "net_flow_mm"]]
        .rename(columns={"net_flow_mm": "target_flow_mm"})
    )
    target["recorded_date"] = pd.to_datetime(target["recorded_date"]).dt.date
    feature_df = feature_df.copy()
    feature_df["recorded_date"] = pd.to_datetime(feature_df["recorded_date"]).dt.date

    # Shift target by -1 in each segment's date order
    merged_frames = []
    for seg in feature_df["segment"].unique():
        seg_feats = feature_df[feature_df["segment"] == seg].sort_values("recorded_date").copy()
        seg_target = target[target["segment"] == seg].sort_values("recorded_date").copy()
        seg_feats = seg_feats.merge(seg_target, on=["recorded_date", "segment"], how="left")
        seg_feats["target_flow_mm"] = seg_feats["target_flow_mm"].shift(-1)
        merged_frames.append(seg_feats)

    return pd.concat(merged_frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

FEATURE_COLS = [
    "flow_lag_1", "flow_lag_5", "flow_lag_10", "flow_lag_21",
    "roll_mean_5", "roll_std_5", "roll_mean_21", "roll_std_21",
    "day_of_week", "day_of_month", "is_month_end", "is_payroll_day",
    "is_quarter_end", "is_holiday_adj", "rate_pct", "rate_delta_21",
]


def upsert_features(df: pd.DataFrame, engine=None) -> int:
    eng = engine or get_engine()
    rows = 0
    with eng.begin() as conn:
        for _, row in df.iterrows():
            conn.execute(
                text(
                    """
                    INSERT INTO daily_features (
                        recorded_date, segment,
                        flow_lag_1, flow_lag_5, flow_lag_10, flow_lag_21,
                        roll_mean_5, roll_std_5, roll_mean_21, roll_std_21,
                        day_of_week, day_of_month, is_month_end, is_payroll_day,
                        is_quarter_end, is_holiday_adj, rate_pct, rate_delta_21
                    ) VALUES (
                        :recorded_date, :segment,
                        :flow_lag_1, :flow_lag_5, :flow_lag_10, :flow_lag_21,
                        :roll_mean_5, :roll_std_5, :roll_mean_21, :roll_std_21,
                        :day_of_week, :day_of_month, :is_month_end, :is_payroll_day,
                        :is_quarter_end, :is_holiday_adj, :rate_pct, :rate_delta_21
                    )
                    ON CONFLICT (recorded_date, segment) DO UPDATE SET
                        flow_lag_1 = EXCLUDED.flow_lag_1,
                        flow_lag_5 = EXCLUDED.flow_lag_5,
                        roll_mean_21 = EXCLUDED.roll_mean_21,
                        rate_pct = EXCLUDED.rate_pct,
                        rate_delta_21 = EXCLUDED.rate_delta_21
                    """
                ),
                {col: (None if pd.isna(row.get(col)) else row[col]) for col in
                 ["recorded_date", "segment"] + FEATURE_COLS},
            )
            rows += 1
    return rows


def run_feature_pipeline(engine=None) -> pd.DataFrame:
    """End-to-end: load raw balances → compute features → upsert → return."""
    raw = load_balances(engine=engine)
    if raw.empty:
        raise RuntimeError("No balance data found. Run ingestion pipeline first.")
    features = build_all_features(raw)
    upsert_features(features, engine=engine)
    log.info("Feature pipeline produced %d rows.", len(features))
    return features
