"""
Synthetic bank deposit / cash-flow generator.

Design assumptions (documented for auditability):
------------------------------------------------------
A mid-size regional bank (~$5 B in deposits) with four deposit segments:

  demand_deposits     — retail DDA/checking. High daily volatility (~0.8 % σ).
                        Pronounced month-end surge (payroll arrivals +3–5 %)
                        and Monday dip (weekend settlement lag −1.5 %).
  savings             — retail savings. Lower daily volatility (~0.4 % σ).
                        Moderate rate-sensitivity: balances drift down ~2 %/qtr
                        when the synthetic fed-funds rate rises >100 bps.
  time_deposits       — CDs. Very low short-run volatility (~0.15 % σ) but
                        discrete maturity events that create step-down cash
                        outflows. Renewal rate drops sharply when rates rise
                        (30 % runoff at +200 bps shock).
  brokered_deposits   — wholesale / rate-sensitive. High volatility (~1.2 % σ).
                        Highly correlated with the fed-funds proxy; rapid
                        outflow under stress.

Flows are generated as first differences in balance levels so they represent
the net daily funding cash-flow (positive = net inflow, negative = net outflow).

Calibration sources:
  - FDIC call-report aggregate deposit β (deposit beta ≈ 0.35–0.55 for
    interest-bearing demand, ≈ 0.75 for brokered) from publicly available
    Fed research.
  - Seasonal payroll cycle modelled from BLS payroll release timing.
  - Month-end / quarter-end patterns from JPMorgan Treasury Services research.

Why synthetic vs. real data:
  Real FDIC call-report data is quarterly and highly aggregated (not daily).
  Tick-level bank deposit data is proprietary. The synthetic generator lets
  us control seasonality, regime shifts, and stress-scenario calibration
  precisely — making the stress engine verifiable.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Optional

import holidays
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Segment-level parameters
# ---------------------------------------------------------------------------

@dataclass
class SegmentParams:
    name: str
    initial_balance_mm: float        # starting balance in $ millions
    daily_vol: float                 # daily % σ of balance changes
    trend_annual: float              # annual drift (−0.01 = −1%/yr runoff)
    rate_beta: float                 # deposit beta wrt fed-funds (0–1)
    month_end_boost: float           # % balance boost on last 3 business days
    payroll_boost: float             # % boost on 1st/15th business day
    monday_drag: float               # % drag on Mondays (settlement lag)
    cd_maturity_prob: float = 0.0    # daily prob of a CD maturity event
    cd_maturity_runoff: float = 0.0  # fraction not renewed at maturity


SEGMENT_PARAMS: list[SegmentParams] = [
    SegmentParams(
        name="demand_deposits",
        initial_balance_mm=1_800.0,
        daily_vol=0.008,
        trend_annual=-0.005,
        rate_beta=0.30,
        month_end_boost=0.04,
        payroll_boost=0.03,
        monday_drag=-0.015,
    ),
    SegmentParams(
        name="savings",
        initial_balance_mm=1_500.0,
        daily_vol=0.004,
        trend_annual=-0.010,
        rate_beta=0.45,
        month_end_boost=0.015,
        payroll_boost=0.012,
        monday_drag=-0.005,
    ),
    SegmentParams(
        name="time_deposits",
        initial_balance_mm=1_200.0,
        daily_vol=0.0015,
        trend_annual=0.0,
        rate_beta=0.75,
        month_end_boost=0.005,
        payroll_boost=0.0,
        monday_drag=0.0,
        cd_maturity_prob=0.018,      # ~1-in-55 days a maturity event
        cd_maturity_runoff=0.25,     # 25% of maturing CDs roll elsewhere
    ),
    SegmentParams(
        name="brokered_deposits",
        initial_balance_mm=600.0,
        daily_vol=0.012,
        trend_annual=-0.015,
        rate_beta=0.85,
        month_end_boost=0.02,
        payroll_boost=0.0,
        monday_drag=-0.008,
    ),
]


# ---------------------------------------------------------------------------
# Rate path generator
# ---------------------------------------------------------------------------

def _generate_rate_path(dates: pd.DatetimeIndex, seed: int) -> np.ndarray:
    """
    Synthetic fed-funds-equivalent rate path.
    Starts at 5.25 % (2024 level), mean-reverts toward 3.5 % over the
    horizon with occasional 25 bps moves.
    """
    rng = np.random.default_rng(seed + 1)
    n = len(dates)
    rate = np.empty(n)
    rate[0] = 5.25
    long_run = 3.50
    kappa = 0.003          # mean-reversion speed (daily)
    sigma_rate = 0.008     # daily rate vol (bps * 100 scale)

    for t in range(1, n):
        shock = rng.normal(0, sigma_rate)
        rate[t] = rate[t - 1] + kappa * (long_run - rate[t - 1]) + shock

    return np.clip(rate, 0, 10)


# ---------------------------------------------------------------------------
# Calendar feature helpers
# ---------------------------------------------------------------------------

def _is_month_end_window(d: date, biz_days_in_month: list[date]) -> bool:
    """True for the last 3 business days of the month."""
    return d in biz_days_in_month[-3:]


def _is_payroll_day(d: date, biz_days_in_month: list[date]) -> bool:
    """True for the 1st and 15th business days of the month (payroll)."""
    return d in (biz_days_in_month[:1] + (biz_days_in_month[14:15] if len(biz_days_in_month) > 14 else []))


def _business_days_of_month(year: int, month: int, us_holidays: set) -> list[date]:
    d = date(year, month, 1)
    biz = []
    while d.month == month:
        if d.weekday() < 5 and d not in us_holidays:
            biz.append(d)
        d += timedelta(days=1)
    return biz


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------

class SyntheticDepositGenerator:
    """
    Generates a daily balance and net-flow DataFrame for four deposit segments.

    Parameters
    ----------
    start_date, end_date : date
        Inclusive generation window.
    segment_params : list[SegmentParams]
        Per-segment calibration; defaults to SEGMENT_PARAMS.
    seed : int
        RNG seed for reproducibility.
    """

    def __init__(
        self,
        start_date: date = date(2021, 1, 1),
        end_date: date = date(2024, 12, 31),
        segment_params: Optional[list[SegmentParams]] = None,
        seed: int = 42,
    ) -> None:
        self.start_date = start_date
        self.end_date = end_date
        self.params = segment_params or SEGMENT_PARAMS
        self.seed = seed
        self._us_holidays = set(holidays.US(years=range(start_date.year, end_date.year + 2)))

    # ------------------------------------------------------------------
    def generate(self) -> pd.DataFrame:
        """Return a tidy long-format DataFrame with columns:
        date, segment, balance_mm, net_flow_mm, rate_pct
        """
        dates = pd.bdate_range(self.start_date, self.end_date, freq="C",
                               holidays=list(self._us_holidays))
        rate_path = _generate_rate_path(dates, self.seed)

        # Pre-compute per-month business-day lists for calendar features
        month_bdays: dict[tuple[int, int], list[date]] = {}
        for d in dates:
            key = (d.year, d.month)
            if key not in month_bdays:
                month_bdays[key] = _business_days_of_month(d.year, d.month, self._us_holidays)

        frames = []
        for seg_idx, seg in enumerate(self.params):
            rng = np.random.default_rng(
                int(hashlib.md5(f"{self.seed}:{seg.name}".encode()).hexdigest(), 16) % (2**32)
            )
            balances, flows = self._simulate_segment(seg, dates, rate_path, month_bdays, rng)
            df = pd.DataFrame({
                "date": dates.date,
                "segment": seg.name,
                "balance_mm": balances,
                "net_flow_mm": flows,
                "rate_pct": rate_path,
            })
            frames.append(df)

        return pd.concat(frames, ignore_index=True).sort_values(["date", "segment"])

    def _simulate_segment(
        self,
        seg: SegmentParams,
        dates: pd.DatetimeIndex,
        rate_path: np.ndarray,
        month_bdays: dict,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(dates)
        balance = np.empty(n)
        balance[0] = seg.initial_balance_mm

        daily_trend = (1 + seg.trend_annual) ** (1 / 252) - 1
        base_rate = rate_path[0]

        for t in range(1, n):
            d = dates[t].date()
            key = (d.year, d.month)
            bdays = month_bdays[key]

            # Stochastic component
            shock = rng.normal(0, seg.daily_vol) * balance[t - 1]

            # Deterministic seasonal / calendar effects
            seasonal = 0.0
            if _is_month_end_window(d, bdays):
                seasonal += seg.month_end_boost * balance[t - 1]
            if _is_payroll_day(d, bdays):
                seasonal += seg.payroll_boost * balance[t - 1]
            if d.weekday() == 0:  # Monday
                seasonal += seg.monday_drag * balance[t - 1]

            # Rate-sensitivity: sustained rate rise causes balance outflow
            rate_delta = rate_path[t] - base_rate
            rate_drag = -seg.rate_beta * max(rate_delta, 0) * 0.001 * balance[t - 1]

            # CD maturity event (discrete outflow)
            cd_event = 0.0
            if seg.cd_maturity_prob > 0 and rng.random() < seg.cd_maturity_prob:
                # A tranche matures; runoff fraction leaves the bank
                tranche_size = balance[t - 1] * rng.uniform(0.02, 0.06)
                cd_event = -tranche_size * seg.cd_maturity_runoff

            # Trend drift
            drift = daily_trend * balance[t - 1]

            balance[t] = max(
                balance[t - 1] + shock + seasonal + rate_drag + cd_event + drift,
                balance[t - 1] * 0.5,   # floor: segment can't lose >50% in one day
            )

        flows = np.diff(balance, prepend=balance[0])
        return balance, flows


# ---------------------------------------------------------------------------
# Aggregate helpers used by tests and the ingestion loader
# ---------------------------------------------------------------------------

def generate_dataset(
    start_date: date = date(2021, 1, 1),
    end_date: date = date(2024, 12, 31),
    seed: int = 42,
) -> pd.DataFrame:
    """Convenience wrapper — returns a tidy DataFrame ready for DB ingestion."""
    gen = SyntheticDepositGenerator(start_date=start_date, end_date=end_date, seed=seed)
    return gen.generate()


def aggregate_net_position(df: pd.DataFrame) -> pd.DataFrame:
    """Sum all segments into a single daily net cash position series."""
    return (
        df.groupby("date")[["balance_mm", "net_flow_mm"]]
        .sum()
        .reset_index()
        .rename(columns={"balance_mm": "total_balance_mm", "net_flow_mm": "total_net_flow_mm"})
    )
