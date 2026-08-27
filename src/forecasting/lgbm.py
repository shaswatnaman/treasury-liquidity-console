"""
LightGBM quantile-regression forecaster.

Trains three separate LightGBM models per fit() call:
  - α=0.5  → point forecast (median)
  - α=0.10 → lower 80 % prediction interval bound
  - α=0.90 → upper 80 % prediction interval bound
  - α=0.025→ lower 95 % bound
  - α=0.975→ upper 95 % bound

Features used: all lag / rolling / calendar / rate columns built by the
feature pipeline. Multi-step forecasting is done recursively — each step's
point forecast is fed back as input features for the next step.

Why LightGBM over linear regression:
  - Captures non-linear interactions (e.g. rate shock × month-end)
  - Built-in quantile objective avoids distributional assumptions
  - Fast training makes walk-forward CV tractable on 1 000-day histories
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
    _LGB_AVAILABLE = True
except ImportError:
    _LGB_AVAILABLE = False

from src.features.pipeline import FEATURE_COLS, build_features_for_segment
from .base import BaseForecaster, ForecastResult


_QUANTILES = {
    "q025": 0.025,
    "q10":  0.10,
    "q50":  0.50,
    "q90":  0.90,
    "q975": 0.975,
}

_LGB_PARAMS_BASE = {
    "objective": "quantile",
    "metric": "quantile",
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 10,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "verbose": -1,
    "n_jobs": -1,
}


class LGBMQuantileForecaster(BaseForecaster):
    """
    Gradient-boosted quantile regression using LightGBM.

    Accepts an optional exog (feature) DataFrame aligned with the series.
    If exog is not provided, features are reconstructed from the raw series
    via build_features_for_segment.
    """

    name = "lgbm_quantile"

    def __init__(self, segment: str = "demand_deposits") -> None:
        if not _LGB_AVAILABLE:
            raise ImportError("lightgbm is required for LGBMQuantileForecaster.")
        self.segment = segment
        self._models: dict[str, lgb.LGBMRegressor] = {}
        self._feature_cols: list[str] = FEATURE_COLS
        self._last_features: Optional[pd.DataFrame] = None
        self._series: Optional[pd.Series] = None

    # ------------------------------------------------------------------
    def fit(self, series: pd.Series, exog: Optional[pd.DataFrame] = None) -> "LGBMQuantileForecaster":
        self._series = series.copy()

        if exog is None:
            # Build features on the fly from the series
            raw_df = pd.DataFrame({
                "recorded_date": series.index,
                "segment": self.segment,
                "net_flow_mm": series.values,
                "rate_pct": 5.0,  # stub rate if not provided
            })
            feat_df = build_features_for_segment(raw_df)
        else:
            feat_df = exog.copy()

        # Align target
        feat_df = feat_df.copy()
        feat_df["target"] = series.values[: len(feat_df)]  # forward-aligned via attach_target
        feat_df = feat_df.dropna(subset=["target"] + self._feature_cols)

        X = feat_df[self._feature_cols].astype(float)
        y = feat_df["target"].astype(float)

        self._last_features = feat_df.tail(1)[self._feature_cols].copy()

        for q_name, alpha in _QUANTILES.items():
            params = {**_LGB_PARAMS_BASE, "alpha": alpha}
            model = lgb.LGBMRegressor(**params)
            model.fit(X, y)
            self._models[q_name] = model

        return self

    # ------------------------------------------------------------------
    def predict(self, horizon: int = 30, exog_future: Optional[pd.DataFrame] = None) -> ForecastResult:
        assert self._models and self._series is not None, "Call fit() before predict()."

        # Recursive multi-step prediction
        point   = np.empty(horizon)
        lo_80   = np.empty(horizon)
        hi_80   = np.empty(horizon)
        lo_95   = np.empty(horizon)
        hi_95   = np.empty(horizon)

        # We carry forward a single-row feature state
        current_feat = self._last_features.copy().reset_index(drop=True)
        series_deque = list(self._series.values[-25:])  # rolling window

        for h in range(horizon):
            if exog_future is not None and h < len(exog_future):
                X_h = exog_future.iloc[[h]][self._feature_cols].astype(float)
            else:
                X_h = current_feat[self._feature_cols].astype(float)

            p   = float(self._models["q50"].predict(X_h)[0])
            l80 = float(self._models["q10"].predict(X_h)[0])
            u80 = float(self._models["q90"].predict(X_h)[0])
            l95 = float(self._models["q025"].predict(X_h)[0])
            u95 = float(self._models["q975"].predict(X_h)[0])

            point[h] = p
            lo_80[h] = l80
            hi_80[h] = u80
            lo_95[h] = l95
            hi_95[h] = u95

            # Update rolling features for next step (recursive)
            series_deque.append(p)
            if len(series_deque) > 25:
                series_deque.pop(0)

            sw = np.array(series_deque)
            next_feat = current_feat.copy()
            next_feat["flow_lag_1"]  = sw[-1] if len(sw) >= 1 else 0
            next_feat["flow_lag_5"]  = sw[-5] if len(sw) >= 5 else 0
            next_feat["flow_lag_10"] = sw[-10] if len(sw) >= 10 else 0
            next_feat["flow_lag_21"] = sw[-21] if len(sw) >= 21 else 0
            next_feat["roll_mean_5"]  = sw[-5:].mean() if len(sw) >= 5 else sw.mean()
            next_feat["roll_std_5"]   = sw[-5:].std() if len(sw) >= 5 else 0
            next_feat["roll_mean_21"] = sw[-21:].mean() if len(sw) >= 21 else sw.mean()
            next_feat["roll_std_21"]  = sw[-21:].std() if len(sw) >= 21 else 0
            # Calendar: advance by one business day
            dow = int(current_feat["day_of_week"].iloc[0])
            dom = int(current_feat["day_of_month"].iloc[0])
            next_feat["day_of_week"]  = (dow + 1) % 5
            next_feat["day_of_month"] = min(dom + 1, 28)
            next_feat["is_month_end"] = 0
            next_feat["is_payroll_day"] = 1 if (dom + 1) in (1, 15) else 0
            current_feat = next_feat

        origin = self._series.index[-1]
        target_dates = pd.bdate_range(origin + pd.Timedelta(days=1), periods=horizon).date.tolist()

        return ForecastResult(
            origin_date=origin.date() if hasattr(origin, "date") else origin,
            target_dates=target_dates,
            point=point,
            lower_80=lo_80,
            upper_80=hi_80,
            lower_95=lo_95,
            upper_95=hi_95,
            model_name=self.name,
        )
