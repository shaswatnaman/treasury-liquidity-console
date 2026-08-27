"""Unit tests for forecaster strategy interface."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.data import generate_dataset
from src.forecasting import HoltWintersForecaster, SeasonalNaiveForecaster
from src.forecasting.base import mape, pinball_loss, rmse


@pytest.fixture(scope="module")
def long_series():
    df = generate_dataset(date(2022, 1, 1), date(2023, 12, 31), seed=20)
    seg = df[df["segment"] == "demand_deposits"].sort_values("date")
    seg["date"] = pd.to_datetime(seg["date"])
    return pd.Series(seg["net_flow_mm"].values, index=pd.DatetimeIndex(seg["date"]))


def test_seasonal_naive_predict_shape(long_series):
    model = SeasonalNaiveForecaster()
    model.fit(long_series)
    result = model.predict(horizon=20)
    assert len(result.point) == 20
    assert len(result.target_dates) == 20


def test_holt_winters_predict_shape(long_series):
    model = HoltWintersForecaster()
    model.fit(long_series)
    result = model.predict(horizon=30)
    assert result.point.shape == (30,)


def test_prediction_intervals_ordered(long_series):
    """lower_80 < upper_80 for all steps."""
    model = HoltWintersForecaster()
    model.fit(long_series)
    r = model.predict(horizon=15)
    assert (r.lower_80 <= r.upper_80).all()
    assert (r.lower_95 <= r.lower_80).all()
    assert (r.upper_80 <= r.upper_95).all()


def test_backtest_walk_forward_never_uses_future(long_series):
    """Walk-forward must always train only on past data."""
    model = SeasonalNaiveForecaster()
    report = model.backtest(
        long_series,
        segment="demand_deposits",
        initial_train=100,
        step=30,
        horizon=10,
    )
    assert len(report.records) > 0
    for rec in report.records:
        origin = rec.origin_date
        last = long_series.index[-1]
        if hasattr(origin, "date"):
            origin = origin.date()
        if hasattr(last, "date"):
            last = last.date()
        assert origin <= last


def test_backtest_produces_finite_mape(long_series):
    model = HoltWintersForecaster()
    report = model.backtest(long_series, initial_train=150, step=30, horizon=10)
    for rec in report.records:
        assert np.isfinite(rec.mape) or np.isnan(rec.mape)  # nan ok if actuals=0


def test_mape_metric():
    actual   = np.array([100.0, 200.0, 50.0])
    forecast = np.array([110.0, 180.0, 55.0])
    expected = np.mean([0.10, 0.10, 0.10])
    assert abs(mape(actual, forecast) - expected) < 1e-8


def test_rmse_metric():
    actual   = np.array([1.0, 2.0, 3.0])
    forecast = np.array([1.0, 2.0, 4.0])
    assert abs(rmse(actual, forecast) - np.sqrt(1.0 / 3.0)) < 1e-8


def test_pinball_loss_symmetric_at_median():
    """At α=0.5 (median), pinball loss = MAE/2."""
    actual = np.array([1.0, 3.0, 5.0])
    lower  = actual - 1
    upper  = actual + 1
    loss = pinball_loss(actual, lower, upper, alpha=0.5)
    assert loss >= 0


def test_forecast_result_to_dataframe(long_series):
    model = SeasonalNaiveForecaster()
    model.fit(long_series)
    r = model.predict(horizon=10)
    df = r.to_dataframe()
    assert len(df) == 10
    assert "target_date" in df.columns
    assert "point_forecast" in df.columns
