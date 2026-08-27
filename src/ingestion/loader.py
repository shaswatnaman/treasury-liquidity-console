"""Bulk-load a deposit DataFrame into Postgres daily_balances & daily_net_position."""

from __future__ import annotations

import io
import logging
from datetime import date
from typing import Optional

import pandas as pd
from sqlalchemy import create_engine, text

from src.config import get_settings

log = logging.getLogger(__name__)


def get_engine():
    settings = get_settings()
    return create_engine(settings.postgres_dsn, pool_pre_ping=True)


def apply_schema(engine=None) -> None:
    """Run schema.sql idempotently against the target database."""
    import pathlib

    schema_path = pathlib.Path(__file__).parent / "schema.sql"
    sql = schema_path.read_text()
    eng = engine or get_engine()
    with eng.begin() as conn:
        conn.execute(text(sql))
    log.info("Schema applied.")


def upsert_balances(df: pd.DataFrame, engine=None) -> int:
    """
    Upsert rows from df into daily_balances.

    df must have columns: date, segment, balance_mm, net_flow_mm, rate_pct
    Returns the number of rows written.
    """
    eng = engine or get_engine()
    df = df.copy()
    df = df.rename(columns={"date": "recorded_date"})
    df["recorded_date"] = pd.to_datetime(df["recorded_date"]).dt.date

    # Use a staging CTE pattern for upsert via raw SQL
    rows_written = 0
    with eng.begin() as conn:
        for _, row in df.iterrows():
            conn.execute(
                text(
                    """
                    INSERT INTO daily_balances
                        (recorded_date, segment, balance_mm, net_flow_mm, rate_pct)
                    VALUES
                        (:recorded_date, :segment, :balance_mm, :net_flow_mm, :rate_pct)
                    ON CONFLICT (recorded_date, segment) DO UPDATE SET
                        balance_mm  = EXCLUDED.balance_mm,
                        net_flow_mm = EXCLUDED.net_flow_mm,
                        rate_pct    = EXCLUDED.rate_pct,
                        ingested_at = NOW()
                    """
                ),
                {
                    "recorded_date": row["recorded_date"],
                    "segment": row["segment"],
                    "balance_mm": float(row["balance_mm"]),
                    "net_flow_mm": float(row["net_flow_mm"]),
                    "rate_pct": float(row["rate_pct"]),
                },
            )
            rows_written += 1

    log.info("Upserted %d balance rows.", rows_written)
    return rows_written


def upsert_net_position(df_agg: pd.DataFrame, engine=None) -> int:
    """Upsert daily_net_position from an aggregated DataFrame."""
    eng = engine or get_engine()
    rows_written = 0
    with eng.begin() as conn:
        for _, row in df_agg.iterrows():
            conn.execute(
                text(
                    """
                    INSERT INTO daily_net_position
                        (recorded_date, total_balance_mm, total_net_flow_mm)
                    VALUES
                        (:recorded_date, :total_balance_mm, :total_net_flow_mm)
                    ON CONFLICT (recorded_date) DO UPDATE SET
                        total_balance_mm  = EXCLUDED.total_balance_mm,
                        total_net_flow_mm = EXCLUDED.total_net_flow_mm,
                        ingested_at       = NOW()
                    """
                ),
                {
                    "recorded_date": pd.to_datetime(row["date"]).date()
                    if "date" in row.index
                    else row["recorded_date"],
                    "total_balance_mm": float(row["total_balance_mm"]),
                    "total_net_flow_mm": float(row["total_net_flow_mm"]),
                },
            )
            rows_written += 1
    log.info("Upserted %d net-position rows.", rows_written)
    return rows_written


def load_balances(
    segment: Optional[str] = None,
    start: Optional[date] = None,
    end: Optional[date] = None,
    engine=None,
) -> pd.DataFrame:
    """Pull daily_balances from Postgres, optionally filtered."""
    eng = engine or get_engine()
    clauses = []
    params: dict = {}
    if segment:
        clauses.append("segment = :segment")
        params["segment"] = segment
    if start:
        clauses.append("recorded_date >= :start")
        params["start"] = start
    if end:
        clauses.append("recorded_date <= :end")
        params["end"] = end

    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = f"SELECT * FROM daily_balances {where} ORDER BY recorded_date, segment"
    with eng.connect() as conn:
        return pd.read_sql(text(sql), conn, params=params)


def load_net_position(
    start: Optional[date] = None,
    end: Optional[date] = None,
    engine=None,
) -> pd.DataFrame:
    eng = engine or get_engine()
    clauses = []
    params: dict = {}
    if start:
        clauses.append("recorded_date >= :start")
        params["start"] = start
    if end:
        clauses.append("recorded_date <= :end")
        params["end"] = end
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = f"SELECT * FROM daily_net_position {where} ORDER BY recorded_date"
    with eng.connect() as conn:
        return pd.read_sql(text(sql), conn, params=params)
