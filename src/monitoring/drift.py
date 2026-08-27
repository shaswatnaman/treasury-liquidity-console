"""
Drift monitoring.

Computes a rolling-window MAPE on recent forecast errors and compares it
against a configurable threshold. When MAPE exceeds the threshold, a drift
event is written to drift_log and a structured log warning is emitted.

This is the model-monitoring layer: in a production system this would
trigger a retraining pipeline (e.g., a Prefect flow or a GitHub Actions
workflow_dispatch). Here it flags the event and logs it for the dashboard.

Why rolling MAPE and not a classifier-based drift test:
  - Deposit flow is a regression target; drift in forecast accuracy is
    directly observable from prediction errors.
  - Statistical distribution tests (KS, PSI) require a stable reference
    window and are sensitive to seasonal regime changes — rolling MAPE is
    more robust for short-memory treasury data.
"""

from __future__ import annotations

import logging
from datetime import datetime

import numpy as np
import pandas as pd
from sqlalchemy import text

from src.config import get_settings
from src.ingestion.loader import get_engine

log = logging.getLogger(__name__)


def _compute_rolling_mape(actuals: np.ndarray, forecasts: np.ndarray, window: int = 21) -> float:
    n = min(len(actuals), len(forecasts), window)
    a = actuals[-n:]
    f = forecasts[-n:]
    mask = a != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((a[mask] - f[mask]) / a[mask])))


def check_drift(
    model_name: str,
    segment: str,
    engine=None,
    window: int = 21,
) -> dict:
    """
    Pull the most recent `window` backtest fold errors for (model, segment),
    compute rolling MAPE, compare to threshold, and log the result.

    Returns a dict with keys: window_mape, threshold, flagged.
    """
    settings = get_settings()
    eng = engine or get_engine()
    threshold = settings.drift_mape_threshold

    sql = """
        SELECT mape
        FROM   backtest_results
        WHERE  model_name = :model AND segment = :seg
          AND  mape IS NOT NULL
        ORDER  BY origin_date DESC
        LIMIT  :window
    """
    with eng.connect() as conn:
        rows = conn.execute(
            text(sql), {"model": model_name, "seg": segment, "window": window}
        ).fetchall()

    if not rows:
        log.debug("No backtest rows for %s / %s — skipping drift check.", model_name, segment)
        return {"window_mape": None, "threshold": threshold, "flagged": False}

    mape_values = np.array([r[0] for r in rows if r[0] is not None], dtype=float)
    window_mape = float(np.mean(mape_values))
    flagged = window_mape > threshold

    if flagged:
        log.warning(
            "DRIFT DETECTED — model=%s segment=%s window_mape=%.4f threshold=%.4f",
            model_name, segment, window_mape, threshold,
        )

    # Persist to drift_log
    with eng.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO drift_log
                    (logged_at, model_name, segment, window_mape, threshold, flagged)
                VALUES
                    (:logged_at, :model, :seg, :window_mape, :threshold, :flagged)
                """
            ),
            {
                "logged_at":   datetime.utcnow(),
                "model":       model_name,
                "seg":         segment,
                "window_mape": window_mape,
                "threshold":   threshold,
                "flagged":     flagged,
            },
        )

    return {"window_mape": window_mape, "threshold": threshold, "flagged": flagged}


def run_all_drift_checks(engine=None) -> pd.DataFrame:
    """Run drift checks for all (model, segment) pairs present in backtest_results."""
    eng = engine or get_engine()
    with eng.connect() as conn:
        pairs = conn.execute(
            text("SELECT DISTINCT model_name, segment FROM backtest_results")
        ).fetchall()

    results = []
    for model_name, segment in pairs:
        r = check_drift(model_name=model_name, segment=segment, engine=eng)
        r["model_name"] = model_name
        r["segment"] = segment
        results.append(r)

    return pd.DataFrame(results)
