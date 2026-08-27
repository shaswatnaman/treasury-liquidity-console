"""FastAPI application entry-point."""

from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routers import forecast, liquidity, scenarios
from src.api.schemas import BacktestSummaryResponse, BacktestSummaryRow, HealthResponse
from src.config import get_settings

logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="Treasury Liquidity Console API",
    description=(
        "Forecast, stress-test, and liquidity-buffer endpoints for a "
        "simulated bank treasury/ALM desk."
    ),
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(forecast.router, prefix="/api/v1")
app.include_router(scenarios.router, prefix="/api/v1")
app.include_router(liquidity.router, prefix="/api/v1")


@app.get("/health", response_model=HealthResponse, tags=["Meta"])
def health() -> HealthResponse:
    from sqlalchemy import text
    from src.ingestion.loader import get_engine

    try:
        engine = get_engine()
        with engine.connect() as conn:
            row = conn.execute(text("SELECT COUNT(*) FROM daily_balances")).scalar()
        return HealthResponse(status="ok", db_connected=True, data_rows=row or 0)
    except Exception:
        return HealthResponse(status="degraded", db_connected=False, data_rows=0)


@app.get("/api/v1/backtest/summary", response_model=BacktestSummaryResponse, tags=["Backtest"])
def backtest_summary() -> BacktestSummaryResponse:
    from sqlalchemy import text
    from src.ingestion.loader import get_engine

    engine = get_engine()
    sql = """
        SELECT model_name, segment,
               AVG(mape)            AS mean_mape,
               AVG(rmse)            AS mean_rmse,
               AVG(pinball_loss_80) AS mean_pinball_80
        FROM backtest_results
        GROUP BY model_name, segment
        ORDER BY mean_mape
    """
    with engine.connect() as conn:
        rows = conn.execute(text(sql)).fetchall()

    return BacktestSummaryResponse(
        rows=[
            BacktestSummaryRow(
                model_name=r[0],
                segment=r[1],
                mean_mape=float(r[2] or 0),
                mean_rmse=float(r[3] or 0),
                mean_pinball_80=float(r[4] or 0),
            )
            for r in rows
        ]
    )


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run("src.api.main:app", host=settings.api_host, port=settings.api_port, reload=True)
