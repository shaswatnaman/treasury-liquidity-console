"""
Baseline forecasters: Seasonal Naïve and Holt-Winters (ETS).

Seasonal Naïve: forecast = value from the same weekday W weeks ago.
                Intervals from historical residual distribution.

Holt-Winters:   statsmodels ExponentialSmoothing with additive seasonality
                (period = 5 business days). Intervals from simulation.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .base import BaseForecaster, ForecastResult


class SeasonalNaiveForecaster(BaseForecaster):
    """
    Seasonal naïve with a weekly (5-business-day) season.
    Point forecast = value from exactly `season` periods ago.
    Prediction intervals are empirical quantiles of in-sample residuals.
    """

    name = "seasonal_naive"

    def __init__(self, season: int = 5) -> None:
        self.season = season
        self._series: Optional[pd.Series] = None
        self._residuals: Optional[np.ndarray] = None

    def fit(self, series: pd.Series, exog=None) -> "SeasonalNaiveForecaster":
        self._series = series.copy()
        # In-sample residuals for interval estimation
        seasonal_base = series.shift(self.season).dropna()
        actual = series.iloc[self.season :]
        self._residuals = (actual.values - seasonal_base.values)
        return self

    def predict(self, horizon: int = 30, exog_future=None) -> ForecastResult:
        assert self._series is not None, "Call fit() before predict()."
        n = len(self._series)
        point = np.empty(horizon)
        for h in range(horizon):
            look_back = self.season * (h // self.season + 1)
            idx = n - look_back + (h % self.season)
            idx = max(0, min(idx, n - 1))
            point[h] = self._series.iloc[idx]

        # Intervals from empirical residual distribution
        resid = self._residuals if self._residuals is not None else np.array([0.0])
        std_h = np.array([np.std(resid) * np.sqrt(h + 1) for h in range(horizon)])

        origin = self._series.index[-1]
        target_dates = pd.bdate_range(origin + pd.Timedelta(days=1), periods=horizon).date.tolist()

        return ForecastResult(
            origin_date=origin.date() if hasattr(origin, "date") else origin,
            target_dates=target_dates,
            point=point,
            lower_80=point - 1.282 * std_h,
            upper_80=point + 1.282 * std_h,
            lower_95=point - 1.960 * std_h,
            upper_95=point + 1.960 * std_h,
            model_name=self.name,
        )


class HoltWintersForecaster(BaseForecaster):
    """
    Additive Holt-Winters (ETS(A,A,A)) with weekly seasonality.
    Prediction intervals via statsmodels simulate().
    """

    name = "holt_winters"

    def __init__(self, seasonal_periods: int = 5) -> None:
        self.seasonal_periods = seasonal_periods
        self._model_fit = None
        self._series: Optional[pd.Series] = None

    def fit(self, series: pd.Series, exog=None) -> "HoltWintersForecaster":
        self._series = series.copy()
        if len(series) < self.seasonal_periods * 2 + 1:
            # Fall back to simple exponential smoothing when series is too short
            model = ExponentialSmoothing(series, trend="add", seasonal=None)
        else:
            model = ExponentialSmoothing(
                series,
                trend="add",
                seasonal="add",
                seasonal_periods=self.seasonal_periods,
                initialization_method="estimated",
            )
        self._model_fit = model.fit(optimized=True)
        return self

    def predict(self, horizon: int = 30, exog_future=None) -> ForecastResult:
        assert self._model_fit is not None, "Call fit() before predict()."

        point = self._model_fit.forecast(horizon)
        origin = self._series.index[-1]
        target_dates = pd.bdate_range(origin + pd.Timedelta(days=1), periods=horizon).date.tolist()

        # Simulate to get prediction intervals
        try:
            sim = self._model_fit.simulate(nsimulations=horizon, repetitions=500, error="add")
            lower_80 = np.percentile(sim, 10, axis=1)
            upper_80 = np.percentile(sim, 90, axis=1)
            lower_95 = np.percentile(sim, 2.5, axis=1)
            upper_95 = np.percentile(sim, 97.5, axis=1)
        except Exception:
            # Simulation unavailable — use normal approximation from in-sample RMSE
            resid_std = float(np.std(self._model_fit.resid))
            std_h = resid_std * np.sqrt(np.arange(1, horizon + 1))
            lower_80 = point.values - 1.282 * std_h
            upper_80 = point.values + 1.282 * std_h
            lower_95 = point.values - 1.960 * std_h
            upper_95 = point.values + 1.960 * std_h

        return ForecastResult(
            origin_date=origin.date() if hasattr(origin, "date") else origin,
            target_dates=target_dates,
            point=np.asarray(point),
            lower_80=np.asarray(lower_80),
            upper_80=np.asarray(upper_80),
            lower_95=np.asarray(lower_95),
            upper_95=np.asarray(upper_95),
            model_name=self.name,
        )
