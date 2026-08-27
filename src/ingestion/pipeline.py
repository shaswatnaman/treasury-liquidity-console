"""
Prefect ingestion flow.

Pulls synthetic deposit data for a given date range, upserts into Postgres,
and materialises the aggregated net-position table.

Run directly:  python -m src.ingestion.pipeline
Or via Prefect: prefect run -p src/ingestion/pipeline.py -n ingest_deposits
"""

from __future__ import annotations

import logging
from datetime import date

from prefect import flow, task

from src.config import get_settings
from src.data import aggregate_net_position, generate_dataset
from src.ingestion.loader import apply_schema, get_engine, upsert_balances, upsert_net_position

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)


@task(name="apply-schema", retries=2, retry_delay_seconds=5)
def task_apply_schema() -> None:
    apply_schema()


@task(name="generate-synthetic-data")
def task_generate(start: date, end: date, seed: int) -> dict:
    df = generate_dataset(start_date=start, end_date=end, seed=seed)
    log.info("Generated %d rows for %d segments.", len(df), df["segment"].nunique())
    return {"df_json": df.to_json(orient="records", date_format="iso")}


@task(name="upsert-balances", retries=3, retry_delay_seconds=10)
def task_upsert_balances(payload: dict) -> int:
    import pandas as pd
    df = pd.read_json(payload["df_json"])
    return upsert_balances(df)


@task(name="upsert-net-position", retries=3, retry_delay_seconds=10)
def task_upsert_net_position(payload: dict) -> int:
    import pandas as pd
    df = pd.read_json(payload["df_json"])
    agg = aggregate_net_position(df)
    return upsert_net_position(agg)


@flow(name="ingest-treasury-deposits", log_prints=True)
def ingest_flow(
    start: date = date(2021, 1, 1),
    end: date = date(2024, 12, 31),
) -> None:
    settings = get_settings()
    task_apply_schema()
    payload = task_generate(start=start, end=end, seed=settings.synthetic_seed)
    task_upsert_balances(payload)
    task_upsert_net_position(payload)
    log.info("Ingestion flow complete.")


if __name__ == "__main__":
    ingest_flow()
