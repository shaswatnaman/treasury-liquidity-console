# Treasury Liquidity Forecasting & Stress-Test Console

A production-shaped, multi-service system for a simulated regional bank treasury/ALM desk.
Forecasts daily net cash position across deposit segments, runs Monte Carlo stress scenarios
calibrated to historical crises, and reports a **"days of stressed liquidity coverage"** number
a treasury analyst can defend to a risk committee.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                          Data Layer                                          │
│                                                                              │
│  SyntheticDepositGenerator ──► Prefect Ingestion Flow                       │
│  (src/data/synthetic_generator.py)   (src/ingestion/pipeline.py)            │
│                                          │                                   │
│                                          ▼                                   │
│                              TimescaleDB / PostgreSQL                        │
│                    ┌─────────────────────────────────────┐                   │
│                    │  daily_balances  (hypertable)        │                   │
│                    │  daily_net_position (hypertable)     │                   │
│                    │  daily_features                      │                   │
│                    │  forecasts  │  backtest_results      │                   │
│                    │  stress_results  │  drift_log        │                   │
│                    └─────────────────────────────────────┘                   │
└──────────────────────────────────────────────────────────────────────────────┘
          │
          ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                        Processing Layer                                      │
│                                                                              │
│  Feature Pipeline (src/features/pipeline.py)                                │
│    lag_1/5/10/21 · rolling mean/std · calendar · rate-delta                 │
│                                                                              │
│  Forecasting Strategy (src/forecasting/)                   ┌─ MLflow ──────┐│
│  ┌────────────────┐  ┌──────────┐  ┌────────┐  ┌───────┐  │ experiment    ││
│  │ SeasonalNaive  │  │Holt-     │  │ SARIMA │  │ LGBM  │  │ tracking      ││
│  │ (baseline)     │  │Winters   │  │(BIC    │  │Quantile│  │ per fold      ││
│  └────────────────┘  └──────────┘  │select) │  │(α=0.10│  │               ││
│         ▲                  ▲       └────────┘  │ 0.50  │  │ MAPE          ││
│         └──────────────────┴────────────────── │ 0.90) │  │ Pinball loss  ││
│                                                 └───────┘  └───────────────┘│
│  Walk-Forward Backtester (rolling-origin, never k-fold)                     │
└──────────────────────────────────────────────────────────────────────────────┘
          │
          ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                        Stress & Risk Layer                                   │
│                                                                              │
│  MonteCarloStressEngine (src/stress/engine.py)                              │
│    Bivariate log-normal runoff sampling · phase schedules                   │
│    Correlated brokered/demand shocks (Cholesky decomposition)               │
│    Scenarios: baseline · 2008-crisis · 2020-covid · custom                  │
│                                                                              │
│  LiquidityBufferCalculator (src/stress/liquidity_buffer.py)                │
│    Basel LCR-inspired HQLA haircuts (T1 0% · T2A 15% · T2B 50%)            │
│    Days-of-coverage: p05 · p50 · p95 across 2 000 simulated paths          │
│    PASS/FAIL vs. configurable threshold (default: 30 days)                  │
└──────────────────────────────────────────────────────────────────────────────┘
          │
          ▼
┌────────────────────────────┐   ┌──────────────────────────────────────────┐
│  FastAPI Service           │   │  Plotly Dash Console (port 8050)         │
│  (src/api/main.py)         │   │  ┌────────────┬──────────┬─────────────┐ │
│  port 8000                 │   │  │  Forecast  │  Stress  │  Backtest   │ │
│                            │   │  │  Chart +   │  Sliders │  Accuracy   │ │
│  POST /api/v1/forecast/    │◄──┤  │  CI bands  │  Gauge   │  Table      │ │
│  POST /api/v1/stress/run   │   │  ├────────────┴──────────┴─────────────┤ │
│  POST /api/v1/liquidity/.. │   │  │         Monitoring / Drift          │ │
│  GET  /api/v1/backtest/... │   │  └─────────────────────────────────────┘ │
│  GET  /health              │   └──────────────────────────────────────────┘
└────────────────────────────┘
          │
          ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  Monitoring (src/monitoring/drift.py)                                        │
│  Rolling 21-day MAPE vs. threshold · drift_log table · dashboard alert      │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## Quick Start

### Prerequisites

- Docker ≥ 24 and Docker Compose v2
- (For local dev) Python 3.11, `pip install -e ".[dev]"`

### One-command stack launch

```bash
docker-compose up --build
```

This starts:
| Service    | Port | What it does                                     |
|------------|------|--------------------------------------------------|
| `db`       | 5432 | TimescaleDB (Postgres 15 + time-series engine)   |
| `mlflow`   | 5000 | Experiment tracking UI                           |
| `ingestion`| —    | One-shot ETL: generates 4 yrs synthetic data, loads DB |
| `api`      | 8000 | FastAPI service (docs at `/docs`)                |
| `dashboard`| 8050 | Plotly Dash treasury console                     |

Once running, open:
- **Dashboard**: http://localhost:8050
- **API docs (Swagger)**: http://localhost:8000/docs
- **MLflow UI**: http://localhost:5000

---

## Local Development

```bash
# 1. Start only the database
docker-compose up db -d

# 2. Install Python deps
pip install -e ".[dev]"

# 3. Copy env and edit if needed
cp .env.example .env

# 4. Run ingestion (populates DB)
python -m src.ingestion.pipeline

# 5. Build features
python -c "from src.features.pipeline import run_feature_pipeline; run_feature_pipeline()"

# 6. Run backtests (logs to MLflow)
python -m src.forecasting.backtester

# 7. Run drift checks
python -c "from src.monitoring.drift import run_all_drift_checks; print(run_all_drift_checks())"

# 8. Start API
python -m src.api.main

# 9. Start dashboard (in another terminal)
python src/dashboard/app.py
```

---

## Running Tests

```bash
# Unit tests only (no DB required — uses synthetic data in-memory)
pytest tests/unit/ -v

# Integration tests (requires DB on localhost:5432)
pytest tests/integration/ -v

# All tests with coverage
pytest --cov=src --cov-report=term-missing
```

---

## Data Decision: Synthetic vs. Real

**Chosen: Synthetic data generated by `src/data/synthetic_generator.py`.**

Real FDIC call-report data is quarterly and highly aggregated — it contains
no daily flows, no segment-level granularity, and no rate-path linkage. The
nearest public alternative (Federal Reserve H.8 statistical release) provides
weekly aggregate commercial-bank deposit data, insufficient for daily
liquidity modelling.

The synthetic generator is **itself a demonstrable engineering artifact**: it
encodes documented assumptions (deposit beta from published Fed research,
payroll-cycle timing from BLS, seasonal patterns from JPMorgan Treasury
Services research) as tested, versioned Python code with explicit calibration
comments. Every assumption is visible and auditable in a way a downloaded CSV
is not.

---

## Model Card

| Segment | Recommended Model | Rationale |
|---|---|---|
| `demand_deposits` | **LightGBM Quantile** | Highest daily volatility; non-linear interactions between payroll day, month-end, and Monday-drag captured by tree features. |
| `savings` | **Holt-Winters** | Smooth trend + weekly seasonality; additive ETS fits well. Rate-sensitivity captured via Kalman-smoothed level updates. |
| `time_deposits` | **SARIMA** | Discrete maturity events create ARIMA-style moving-average structure; grid-searched order picks this up. |
| `brokered_deposits` | **LightGBM Quantile** | Highest rate-sensitivity and volatility; quantile intervals are critical here for stressed-scenario coverage. |

All models are evaluated using **walk-forward (rolling-origin) cross-validation** with a 252-day initial training window and 30-day steps. Random k-fold is never used — it would leak future information into training folds on a time series.

**Metrics reported**: MAPE (point accuracy) and Pinball Loss at 80 % coverage (interval calibration). Both are tracked per model per segment in MLflow.

---

## Stress-Scenario Methodology

Scenarios are YAML files in `scenarios/`. Each encodes:
- **Segment runoff rates** (% of balance per day, log-normally distributed)
- **Phase schedule** (early acute phase vs. sustained tail)
- **Rate shock** (bps, propagated via deposit-beta to additional runoff)
- **Correlation structure** (Cholesky-decomposed bivariate sampling for brokered/demand co-movement)

| Scenario | Description | Key calibration |
|---|---|---|
| `baseline.yaml` | Mild adverse quarter | Low runoffs, no correlation |
| `historical_2008.yaml` | Sept–Oct 2008 freeze | Brokered 8 %/day peak, ρ=0.65, +150 bps |
| `historical_2020.yaml` | March 2020 COVID | Brokered 5 %/day, demand inflow phase 1, −200 bps |
| `custom_template.yaml` | Analyst-specified | Copy and parameterise |

Coverage is reported at the **5th, 50th, and 95th percentile** of 2 000 simulated paths. The regulatory-style threshold (default: 30 days) is configurable via `REGULATORY_COVERAGE_DAYS_THRESHOLD` env var.

---

## Project Structure

```
treasury-liquidity-console/
├── src/
│   ├── config/          # Pydantic settings (env-driven)
│   ├── data/            # Synthetic deposit generator (tested module)
│   ├── ingestion/       # Schema SQL, Postgres loader, Prefect flow
│   ├── features/        # Lag, rolling, calendar, rate feature pipeline
│   ├── forecasting/     # Strategy interface + 4 forecasters + backtester
│   │   ├── base.py      # BaseForecaster ABC, ForecastResult, metrics
│   │   ├── baseline.py  # SeasonalNaive, HoltWinters
│   │   ├── sarima.py    # BIC-selected SARIMA
│   │   ├── lgbm.py      # LightGBM quantile regression
│   │   └── backtester.py# Walk-forward CV + MLflow logging
│   ├── stress/
│   │   ├── engine.py    # Monte Carlo stress engine
│   │   └── liquidity_buffer.py  # HQLA haircuts + days-of-coverage
│   ├── api/             # FastAPI service (forecast / stress / liquidity)
│   ├── dashboard/       # Plotly Dash 4-tab console
│   └── monitoring/      # Rolling MAPE drift detection
├── tests/
│   ├── unit/            # Stress math, feature, forecaster, generator tests
│   └── integration/     # Full pipeline end-to-end (in-memory, no DB)
├── scenarios/           # Versioned YAML stress scenarios
├── infra/               # Dockerfiles per service
├── docker-compose.yml   # Full stack: DB + MLflow + API + Dashboard
├── pyproject.toml       # Dependencies + tool config
└── .github/workflows/ci.yml  # Lint + test on every push
```

---

## CI / CD

GitHub Actions runs on every push:
1. Spin up TimescaleDB service container
2. `ruff check` — linting
3. Apply DB schema
4. `pytest tests/unit/` — unit tests with coverage
5. `pytest tests/integration/` — pipeline integration tests
6. Upload coverage to Codecov

---

## Design Decisions (for code reviewers)

**Pluggable forecaster strategy**: `BaseForecaster` (`src/forecasting/base.py`) defines `fit / predict / backtest`. Every forecaster implements this interface. The API, dashboard, and stress engine call only these three methods and are completely decoupled from which model is used. Adding a new forecaster (Prophet, N-BEATS, etc.) requires only creating a new class — zero changes to callers.

**Walk-forward CV only**: `BaseForecaster.backtest()` expands the training window and forecasts forward. There is no `shuffle=True` anywhere in the codebase.

**Monte Carlo correlation via Cholesky**: brokered and demand deposit shocks are sampled jointly from a bivariate log-normal using Cholesky decomposition. Under systemic stress, these segments co-move (ρ = 0.65 in the 2008 scenario), which a product-of-independent-uniforms approach would miss.

**Config-driven scenarios as YAML**: scenario parameters are versioned YAML files, not hardcoded constants. The API accepts both canned files and inline JSON, making scenario analysis auditable and reproducible.
