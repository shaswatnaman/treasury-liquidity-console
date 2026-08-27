-- Treasury Liquidity Console — Postgres / TimescaleDB schema
-- Run once at startup (idempotent).

CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;

-- Reference table for deposit segments
CREATE TABLE IF NOT EXISTS deposit_segments (
    segment_id   SERIAL PRIMARY KEY,
    name         TEXT NOT NULL UNIQUE,
    description  TEXT,
    created_at   TIMESTAMPTZ DEFAULT NOW()
);

INSERT INTO deposit_segments (name, description)
VALUES
    ('demand_deposits',  'Retail DDA/checking — high daily volatility, payroll-sensitive'),
    ('savings',          'Retail savings — moderate volatility, rate-sensitive'),
    ('time_deposits',    'CDs — low daily volatility, discrete maturity events'),
    ('brokered_deposits','Wholesale / rate-sensitive — highly volatile under stress')
ON CONFLICT (name) DO NOTHING;

-- Main time-series table (converted to hypertable below)
CREATE TABLE IF NOT EXISTS daily_balances (
    recorded_date   DATE        NOT NULL,
    segment         TEXT        NOT NULL REFERENCES deposit_segments(name),
    balance_mm      NUMERIC(14,4) NOT NULL,  -- $ millions
    net_flow_mm     NUMERIC(14,4) NOT NULL,  -- positive = inflow
    rate_pct        NUMERIC(6,4),            -- fed-funds proxy on that day
    ingested_at     TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (recorded_date, segment)
);

SELECT create_hypertable(
    'daily_balances', 'recorded_date',
    if_not_exists => TRUE,
    migrate_data   => TRUE
);

-- Aggregated net position (materialised after ingestion)
CREATE TABLE IF NOT EXISTS daily_net_position (
    recorded_date       DATE PRIMARY KEY,
    total_balance_mm    NUMERIC(14,4) NOT NULL,
    total_net_flow_mm   NUMERIC(14,4) NOT NULL,
    ingested_at         TIMESTAMPTZ DEFAULT NOW()
);

SELECT create_hypertable(
    'daily_net_position', 'recorded_date',
    if_not_exists => TRUE,
    migrate_data   => TRUE
);

-- Feature table (produced by the feature pipeline)
CREATE TABLE IF NOT EXISTS daily_features (
    recorded_date   DATE        NOT NULL,
    segment         TEXT        NOT NULL REFERENCES deposit_segments(name),
    -- lag features
    flow_lag_1      NUMERIC(14,4),
    flow_lag_5      NUMERIC(14,4),
    flow_lag_10     NUMERIC(14,4),
    flow_lag_21     NUMERIC(14,4),
    -- rolling statistics
    roll_mean_5     NUMERIC(14,4),
    roll_std_5      NUMERIC(14,4),
    roll_mean_21    NUMERIC(14,4),
    roll_std_21     NUMERIC(14,4),
    -- calendar
    day_of_week     SMALLINT,   -- 0=Mon … 6=Sun
    day_of_month    SMALLINT,
    is_month_end    BOOLEAN,
    is_payroll_day  BOOLEAN,
    is_quarter_end  BOOLEAN,
    is_holiday_adj  BOOLEAN,    -- day adjacent to a US holiday
    -- rate
    rate_pct        NUMERIC(6,4),
    rate_delta_21   NUMERIC(6,4),  -- 21-day rate change
    PRIMARY KEY (recorded_date, segment)
);

-- Forecast store (one row per forecast origin × horizon × model)
CREATE TABLE IF NOT EXISTS forecasts (
    forecast_id     BIGSERIAL PRIMARY KEY,
    origin_date     DATE        NOT NULL,
    target_date     DATE        NOT NULL,
    segment         TEXT        NOT NULL,
    model_name      TEXT        NOT NULL,
    point_forecast  NUMERIC(14,4),
    lower_80        NUMERIC(14,4),
    upper_80        NUMERIC(14,4),
    lower_95        NUMERIC(14,4),
    upper_95        NUMERIC(14,4),
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_forecasts_origin ON forecasts (origin_date, segment, model_name);

-- Backtest results
CREATE TABLE IF NOT EXISTS backtest_results (
    run_id          TEXT        NOT NULL,   -- MLflow run id
    model_name      TEXT        NOT NULL,
    segment         TEXT        NOT NULL,
    origin_date     DATE        NOT NULL,
    mape            NUMERIC(10,6),
    pinball_loss_80 NUMERIC(10,6),
    rmse            NUMERIC(14,4),
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (run_id, origin_date, segment)
);

-- Stress scenario results
CREATE TABLE IF NOT EXISTS stress_results (
    result_id           BIGSERIAL PRIMARY KEY,
    scenario_name       TEXT        NOT NULL,
    run_timestamp       TIMESTAMPTZ DEFAULT NOW(),
    horizon_days        INTEGER,
    days_of_coverage    NUMERIC(8,2),
    passes_threshold    BOOLEAN,
    threshold_days      INTEGER,
    params_json         JSONB,
    percentile_5_coverage  NUMERIC(8,2),
    percentile_50_coverage NUMERIC(8,2),
    percentile_95_coverage NUMERIC(8,2)
);

-- Monitoring / drift log
CREATE TABLE IF NOT EXISTS drift_log (
    logged_at       TIMESTAMPTZ DEFAULT NOW() PRIMARY KEY,
    model_name      TEXT,
    segment         TEXT,
    window_mape     NUMERIC(10,6),
    threshold       NUMERIC(10,6),
    flagged         BOOLEAN
);
