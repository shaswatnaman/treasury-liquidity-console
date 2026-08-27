"""
Forecaster strategy interface.

Every forecaster must implement fit / predict / backtest.
The pluggable strategy pattern means the API, dashboard, and stress engine
are all agnostic to which forecaster is used — they only call these three methods.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class ForecastResult:
    """Single multi-step forecast from one origin date."""
    origin_date: date
    target_dates: list[date]
    point: np.ndarray           # shape (horizon,)
    lower_80: np.ndarray        # 10th percentile
    upper_80: np.ndarray        # 90th percentile
    lower_95: np.ndarray        # 2.5th percentile
    upper_95: np.ndarray        # 97.5th percentile
    model_name: str = ""

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame({
            "origin_date": self.origin_date,
            "target_date": self.target_dates,
            "point_forecast": self.point,
            "lower_80": self.lower_80,
            "upper_80": self.upper_80,
            "lower_95": self.lower_95,
            "upper_95": self.upper_95,
            "model_name": self.model_name,
        })


@dataclass
class BacktestRecord:
    """Metrics for one walk-forward fold."""
    origin_date: date
    segment: str
    model_name: str
    mape: float
    rmse: float
    pinball_loss_80: float   # mean pinball loss at 80th coverage level


@dataclass
class BacktestReport:
    records: list[BacktestRecord] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([vars(r) for r in self.records])

    def summary(self) -> pd.DataFrame:
        df = self.to_dataframe()
        return (
            df.groupby(["model_name", "segment"])[["mape", "rmse", "pinball_loss_80"]]
            .mean()
            .reset_index()
            .sort_values("mape")
        )


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def mape(actual: np.ndarray, forecast: np.ndarray) -> float:
    mask = actual != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((actual[mask] - forecast[mask]) / actual[mask])))


def rmse(actual: np.ndarray, forecast: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - forecast) ** 2)))


def pinball_loss(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float = 0.8) -> float:
    """
    Mean pinball loss averaged over the two quantiles bounding the (1-alpha) PI.
    q_low = (1-alpha)/2, q_high = 1 - (1-alpha)/2.
    """
    q_low  = (1 - alpha) / 2          # 0.10 for 80 % PI
    q_high = 1 - q_low                # 0.90

    def _pinball(y: np.ndarray, q: float, y_hat: np.ndarray) -> float:
        err = y - y_hat
        return float(np.mean(np.where(err >= 0, q * err, (q - 1) * err)))

    return (_pinball(actual, q_low, lower) + _pinball(actual, q_high, upper)) / 2


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class BaseForecaster(ABC):
    """
    Strategy interface all forecasters must implement.

    fit(series)        — train/update internal state on a time-ordered Series
    predict(horizon)   — return ForecastResult for the next `horizon` steps
    backtest(series)   — walk-forward cross-validation returning BacktestReport
    """

    name: str = "base"

    @abstractmethod
    def fit(self, series: pd.Series, exog: Optional[pd.DataFrame] = None) -> "BaseForecaster":
        """Fit on a univariate net-flow series (index = date, values = net_flow_mm)."""
        ...

    @abstractmethod
    def predict(
        self,
        horizon: int = 30,
        exog_future: Optional[pd.DataFrame] = None,
    ) -> ForecastResult:
        """Predict next `horizon` steps from the last fitted date."""
        ...

    def backtest(
        self,
        series: pd.Series,
        segment: str = "unknown",
        initial_train: int = 252,
        step: int = 21,
        horizon: int = 30,
        exog: Optional[pd.DataFrame] = None,
    ) -> BacktestReport:
        """
        Walk-forward (rolling-origin) cross-validation.

        NEVER uses random k-fold — always expands the training window and
        forecasts forward. This prevents look-ahead leakage.

        Parameters
        ----------
        series       : full net-flow time series
        initial_train: number of observations to use for the first training window
        step         : number of observations to advance the origin each fold
        horizon      : forecast horizon per fold
        """
        report = BacktestReport()
        n = len(series)
        origins = range(initial_train, n - horizon, step)

        for origin_idx in origins:
            train = series.iloc[:origin_idx]
            actual = series.iloc[origin_idx : origin_idx + horizon].values

            train_exog = exog.iloc[:origin_idx] if exog is not None else None
            future_exog = exog.iloc[origin_idx : origin_idx + horizon] if exog is not None else None

            try:
                self.fit(train, exog=train_exog)
                result = self.predict(horizon=horizon, exog_future=future_exog)
            except Exception as exc:  # noqa: BLE001
                # Log and skip folds where fitting fails (e.g. insufficient data)
                import logging
                logging.getLogger(__name__).warning(
                    "Fold at origin %d failed for %s: %s", origin_idx, self.name, exc
                )
                continue

            min_len = min(len(actual), len(result.point))
            if min_len == 0:
                continue

            record = BacktestRecord(
                origin_date=series.index[origin_idx],
                segment=segment,
                model_name=self.name,
                mape=mape(actual[:min_len], result.point[:min_len]),
                rmse=rmse(actual[:min_len], result.point[:min_len]),
                pinball_loss_80=pinball_loss(
                    actual[:min_len],
                    result.lower_80[:min_len],
                    result.upper_80[:min_len],
                ),
            )
            report.records.append(record)

        return report
