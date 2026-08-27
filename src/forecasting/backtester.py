"""
Backtesting harness with MLflow experiment tracking.

Runs walk-forward cross-validation for all registered forecasters across
all deposit segments, logs metrics to MLflow, and writes results to Postgres.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Optional

import mlflow
import pandas as pd
from sqlalchemy import text

from src.config import get_settings
from src.ingestion.loader import get_engine, load_balances
from src.features.pipeline import build_features_for_segment, attach_target

from .base import BacktestReport, BaseForecaster
from .baseline import HoltWintersForecaster, SeasonalNaiveForecaster
from .sarima import SARIMAForecaster
from .lgbm import LGBMQuantileForecaster

log = logging.getLogger(__name__)

FORECASTERS: list[BaseForecaster] = [
    SeasonalNaiveForecaster(),
    HoltWintersForecaster(),
    SARIMAForecaster(),
    LGBMQuantileForecaster(),
]


def _save_backtest_results(report: BacktestReport, run_id: str, engine) -> None:
    df = report.to_dataframe()
    with engine.begin() as conn:
        for _, row in df.iterrows():
            conn.execute(
                text(
                    """
                    INSERT INTO backtest_results
                        (run_id, model_name, segment, origin_date, mape, pinball_loss_80, rmse)
                    VALUES
                        (:run_id, :model_name, :segment, :origin_date, :mape, :pinball_loss_80, :rmse)
                    ON CONFLICT (run_id, origin_date, segment) DO NOTHING
                    """
                ),
                {
                    "run_id": run_id,
                    "model_name": row["model_name"],
                    "segment": row["segment"],
                    "origin_date": row["origin_date"],
                    "mape": float(row["mape"]) if not pd.isna(row["mape"]) else None,
                    "pinball_loss_80": float(row["pinball_loss_80"]),
                    "rmse": float(row["rmse"]),
                },
            )


def run_backtests(
    forecasters: Optional[list[BaseForecaster]] = None,
    engine=None,
    experiment_name: str = "treasury-backtest",
) -> pd.DataFrame:
    """
    Run walk-forward backtest for each (forecaster × segment) combination.
    Logs metrics to MLflow; returns a summary DataFrame.
    """
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(experiment_name)

    eng = engine or get_engine()
    raw = load_balances(engine=eng)
    if raw.empty:
        raise RuntimeError("No data in daily_balances. Run ingestion first.")

    forecasters = forecasters or FORECASTERS
    all_summaries = []

    for seg in raw["segment"].unique():
        seg_df = raw[raw["segment"] == seg].copy()
        seg_df["recorded_date"] = pd.to_datetime(seg_df["recorded_date"])
        seg_df = seg_df.sort_values("recorded_date")

        series = pd.Series(
            seg_df["net_flow_mm"].values,
            index=pd.DatetimeIndex(seg_df["recorded_date"]),
            name="net_flow_mm",
        )

        # Build features for LGBM
        feat_df = build_features_for_segment(seg_df.rename(columns={"recorded_date": "recorded_date"}))
        feat_with_target = attach_target(feat_df, seg_df.rename(columns={"recorded_date": "recorded_date"}))

        for forecaster in forecasters:
            with mlflow.start_run(run_name=f"{forecaster.name}_{seg}") as run:
                mlflow.log_params({
                    "model": forecaster.name,
                    "segment": seg,
                    "initial_train_days": settings.backtest_initial_train_days,
                    "step_days": settings.backtest_step_days,
                    "forecast_horizon": settings.forecast_horizon_days,
                })

                # Pass exog only to LGBM
                exog = (
                    feat_with_target
                    if isinstance(forecaster, LGBMQuantileForecaster)
                    else None
                )

                try:
                    report = forecaster.backtest(
                        series=series,
                        segment=seg,
                        initial_train=settings.backtest_initial_train_days,
                        step=settings.backtest_step_days,
                        horizon=settings.forecast_horizon_days,
                        exog=exog,
                    )
                except Exception as exc:
                    log.warning("Backtest failed for %s / %s: %s", forecaster.name, seg, exc)
                    continue

                summary = report.summary()
                if summary.empty:
                    continue

                row = summary.iloc[0]
                mlflow.log_metrics({
                    "mean_mape": float(row["mape"]),
                    "mean_rmse": float(row["rmse"]),
                    "mean_pinball_80": float(row["pinball_loss_80"]),
                })

                _save_backtest_results(report, run.info.run_id, eng)
                all_summaries.append(summary)

    if not all_summaries:
        return pd.DataFrame()

    combined = pd.concat(all_summaries, ignore_index=True)
    log.info("Backtest complete.\n%s", combined.to_string(index=False))
    return combined
