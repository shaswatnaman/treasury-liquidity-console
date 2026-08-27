"""Central settings — loaded once, imported everywhere."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Postgres
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "treasury"
    postgres_user: str = "treasury"
    postgres_password: str = "treasury_secret"

    # MLflow
    mlflow_tracking_uri: str = "http://localhost:5000"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Dashboard
    dash_host: str = "0.0.0.0"
    dash_port: int = 8050

    # Synthetic generator
    synthetic_seed: int = 42

    # Monitoring
    drift_mape_threshold: float = 0.08

    # Backtesting
    backtest_initial_train_days: int = 365
    backtest_step_days: int = 30
    forecast_horizon_days: int = 30

    # Liquidity buffer — configurable regulatory threshold
    regulatory_coverage_days_threshold: int = 30

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
