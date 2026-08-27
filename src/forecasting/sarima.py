"""
SARIMA forecaster.

Uses auto-grid-search over a restricted order space to fit the best
SARIMA(p,d,q)(P,D,Q,5) for a given segment series.
Keeps the search space small (max p,q = 2) to stay fast in backtesting.
Prediction intervals from statsmodels simulation.
"""

from __future__ import annotations

import itertools
import logging
from typing import Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .base import BaseForecaster, ForecastResult

log = logging.getLogger(__name__)

_PDQS = list(itertools.product(range(3), [0, 1], range(3)))   # (p,d,q) candidates
_SEASONAL = [(1, 0, 1, 5), (0, 1, 1, 5), (1, 1, 0, 5)]       # seasonal order candidates


class SARIMAForecaster(BaseForecaster):
    """
    SARIMA with BIC-driven order selection on each fit() call.

    If grid search fails, falls back to SARIMA(1,1,1)(1,0,1,5).
    """

    name = "sarima"

    def __init__(self, max_p: int = 2, max_q: int = 2, seasonal_period: int = 5) -> None:
        self.max_p = max_p
        self.max_q = max_q
        self.seasonal_period = seasonal_period
        self._model_fit = None
        self._series: Optional[pd.Series] = None

    def fit(self, series: pd.Series, exog=None) -> "SARIMAForecaster":
        self._series = series.copy()
        best_bic = np.inf
        best_fit = None

        candidates = list(itertools.product(
            range(self.max_p + 1),
            [0, 1],
            range(self.max_q + 1),
        ))

        for order in candidates:
            for seasonal in _SEASONAL:
                try:
                    m = SARIMAX(
                        series,
                        order=order,
                        seasonal_order=seasonal,
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    ).fit(disp=False)
                    if m.bic < best_bic:
                        best_bic = m.bic
                        best_fit = m
                except Exception:
                    continue

        if best_fit is None:
            log.warning("SARIMA grid search failed; using SARIMA(1,1,1)(1,0,1,5).")
            best_fit = SARIMAX(
                series, order=(1, 1, 1), seasonal_order=(1, 0, 1, 5),
                enforce_stationarity=False, enforce_invertibility=False,
            ).fit(disp=False)

        self._model_fit = best_fit
        return self

    def predict(self, horizon: int = 30, exog_future=None) -> ForecastResult:
        assert self._model_fit is not None, "Call fit() before predict()."

        forecast_obj = self._model_fit.get_forecast(steps=horizon)
        point = forecast_obj.predicted_mean.values
        ci_80 = forecast_obj.conf_int(alpha=0.20)
        ci_95 = forecast_obj.conf_int(alpha=0.05)

        origin = self._series.index[-1]
        target_dates = pd.bdate_range(origin + pd.Timedelta(days=1), periods=horizon).date.tolist()

        return ForecastResult(
            origin_date=origin.date() if hasattr(origin, "date") else origin,
            target_dates=target_dates,
            point=point,
            lower_80=ci_80.iloc[:, 0].values,
            upper_80=ci_80.iloc[:, 1].values,
            lower_95=ci_95.iloc[:, 0].values,
            upper_95=ci_95.iloc[:, 1].values,
            model_name=self.name,
        )
