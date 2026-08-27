"""
Liquidity buffer calculator.

Given:
  - A stressed outflow path (from the Monte Carlo engine)
  - An available liquid-asset buffer (config-driven assumed portfolio)

Computes:
  - "Days of stressed coverage" — how many days the liquid buffer can
    absorb net stressed outflows before it is exhausted
  - Pass/fail against a configurable regulatory-style threshold
    (default: 30 days, mirroring Basel LCR 30-day stress horizon concept)

Liquid asset portfolio (stub/config-driven):
  Tier 1 HQLA: cash + central bank reserves    → 100 % available, 0 % haircut
  Tier 2A HQLA: agency MBS, GSE debt           → 85 % available after haircut
  Tier 2B HQLA: corporate bonds, equities      → 50 % available after haircut

Documented assumption: actual bank HQLA portfolios are proprietary; we use
a representative stub calibrated to a $5 B deposit base where regulatory
LCR ≥ 100 % implies ≥30 days coverage.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import yaml

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# HQLA buffer config
# ---------------------------------------------------------------------------

@dataclass
class LiquidAssetPortfolio:
    """
    Represents the bank's available liquid assets.
    Values are in $ millions.
    """
    cash_reserves_mm: float = 800.0          # Fed reserves + vault cash
    tier2a_hqla_mm: float = 600.0            # Agency MBS, GSE
    tier2b_hqla_mm: float = 200.0            # Investment-grade corporate
    # Haircuts per Basel LCR standard
    tier2a_haircut: float = 0.15             # 15 %
    tier2b_haircut: float = 0.50             # 50 %
    # Cap: Tier 2B ≤ 15 % of total HQLA
    apply_tier2b_cap: bool = True

    @property
    def available_hqla_mm(self) -> float:
        """Net HQLA available after haircuts and caps ($ mm)."""
        t1 = self.cash_reserves_mm
        t2a = self.tier2a_hqla_mm * (1 - self.tier2a_haircut)
        t2b = self.tier2b_hqla_mm * (1 - self.tier2b_haircut)

        total_pre_cap = t1 + t2a + t2b
        if self.apply_tier2b_cap:
            t2b_cap = 0.15 * (t1 + t2a) / 0.85  # Basel Tier 2B cap formula
            t2b = min(t2b, t2b_cap)

        return t1 + t2a + t2b

    @classmethod
    def from_yaml(cls, path: str) -> "LiquidAssetPortfolio":
        with open(path) as f:
            d = yaml.safe_load(f)
        return cls(**d.get("liquid_assets", {}))

    @classmethod
    def from_dict(cls, d: dict) -> "LiquidAssetPortfolio":
        return cls(**d)


# ---------------------------------------------------------------------------
# Coverage calculator
# ---------------------------------------------------------------------------

@dataclass
class CoverageResult:
    scenario_name: str
    available_hqla_mm: float
    # Distribution of days-of-coverage across simulations
    days_p05: float
    days_p50: float
    days_p95: float
    # Regulatory threshold
    threshold_days: int
    passes_threshold: bool          # based on median coverage
    # Surplus/deficit at threshold day (median path)
    buffer_at_threshold_mm: float

    def as_dict(self) -> dict:
        return {
            "scenario_name": self.scenario_name,
            "available_hqla_mm": round(self.available_hqla_mm, 2),
            "days_p05": round(self.days_p05, 1),
            "days_p50": round(self.days_p50, 1),
            "days_p95": round(self.days_p95, 1),
            "threshold_days": self.threshold_days,
            "passes_threshold": self.passes_threshold,
            "buffer_at_threshold_mm": round(self.buffer_at_threshold_mm, 2),
        }


def compute_days_of_coverage(
    stressed_net_paths: np.ndarray,    # shape (n_sims, horizon) — negative = outflow
    hqla_mm: float,
) -> np.ndarray:
    """
    For each simulation path, find the first day the cumulative net outflow
    exhausts the HQLA buffer.  Returns shape (n_sims,) array of days.

    If buffer is never exhausted in the horizon, returns horizon.
    """
    n_sims, H = stressed_net_paths.shape
    days = np.full(n_sims, float(H))  # default: survives full horizon

    # Cumulative outflow (negative values drain the buffer)
    cum = np.cumsum(stressed_net_paths, axis=1)   # shape (n_sims, H)
    # Buffer is exhausted when cumulative outflow <= -hqla_mm (zero remaining)
    exhausted = cum <= -hqla_mm                   # bool (n_sims, H)

    for i in range(n_sims):
        hits = np.where(exhausted[i])[0]
        if len(hits) > 0:
            days[i] = float(hits[0])              # first day buffer is gone

    return days


class LiquidityBufferCalculator:
    """
    Wraps the coverage calculation with scenario and portfolio context.
    """

    def __init__(
        self,
        portfolio: Optional[LiquidAssetPortfolio] = None,
        threshold_days: int = 30,
    ) -> None:
        self.portfolio = portfolio or LiquidAssetPortfolio()
        self.threshold_days = threshold_days

    def evaluate(self, stress_result) -> CoverageResult:
        """
        Parameters
        ----------
        stress_result : StressResult from MonteCarloStressEngine.run()
        """
        hqla = self.portfolio.available_hqla_mm
        net_paths = stress_result.net_stressed_paths  # (n_sims, H)

        days = compute_days_of_coverage(net_paths, hqla)

        p05 = float(np.percentile(days, 5))
        p50 = float(np.percentile(days, 50))
        p95 = float(np.percentile(days, 95))

        # Buffer remaining at threshold day on the median path
        median_path = net_paths[np.argsort(days)[len(days) // 2]]
        cum_at_threshold = float(np.cumsum(median_path)[min(self.threshold_days - 1, len(median_path) - 1)])
        buffer_at_threshold = hqla + cum_at_threshold  # positive = surplus

        result = CoverageResult(
            scenario_name=stress_result.scenario_name,
            available_hqla_mm=hqla,
            days_p05=p05,
            days_p50=p50,
            days_p95=p95,
            threshold_days=self.threshold_days,
            passes_threshold=p50 >= self.threshold_days,
            buffer_at_threshold_mm=buffer_at_threshold,
        )

        log.info(
            "Scenario '%s': p50 coverage=%.1f days | threshold=%d days | %s",
            stress_result.scenario_name,
            p50,
            self.threshold_days,
            "PASS" if result.passes_threshold else "FAIL",
        )
        return result
