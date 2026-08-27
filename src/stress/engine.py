"""
Monte Carlo stress engine.

Applies correlated deposit-runoff and rate-shock scenarios to the forecast
distribution, producing a stressed outflow curve used by the liquidity buffer
calculator.

Scenario methodology (documented for regulatory defensibility):
----------------------------------------------------------------------
Two historical replay scenarios are calibrated loosely to public event data:

  2008_financial_crisis:
    Phase 1 (first 10 days): acute wholesale/brokered runoff at 15–30 % of
    balances, mirroring the Sept–Oct 2008 MMF freeze and interbank stress.
    Phase 2 (days 11–30): demand deposit acceleration at 8–15 % as retail
    confidence erodes. Correlation ρ(brokered, demand) = 0.65.
    Source: FDIC "Crisis and Response" (2017) Chapters 3–4.

  2020_covid_shock:
    Reverse shock — initial inflows (flight to safety) followed by
    time-deposit non-renewal as rates drop to zero. Brokered outflow at
    10–20 %. Correlation structure less severe than 2008.
    Source: Fed "Financial Stability Report" May 2020.

  custom:
    Analyst-specified runoff_pct and rate_shock_bps; no correlation assumed.

Monte Carlo approach:
  - Sample n_simulations paths of (runoff_rate, rate_shock) jointly from
    a bivariate log-normal distribution parameterized by the scenario means
    and a stress-calibrated correlation matrix.
  - Apply to the point forecast to obtain stressed outflow curves.
  - Report days_of_coverage at the 5th, 50th, and 95th percentile of the
    simulated coverage distribution.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import yaml

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Scenario dataclass (loaded from YAML)
# ---------------------------------------------------------------------------

@dataclass
class StressScenario:
    name: str
    description: str
    horizon_days: int
    # Per-segment runoff rates (fraction of balance that flows out per day)
    segment_runoffs: dict[str, float] = field(default_factory=dict)
    # Rate shock in basis points applied to rate-sensitive segments
    rate_shock_bps: float = 0.0
    # Correlation between brokered and demand runoff shocks (for correlated MC)
    runoff_correlation: float = 0.5
    # Volatility scaling on the runoff rates (0 = deterministic, 0.3 = 30 % CoV)
    runoff_vol: float = 0.20
    # Phase schedule: list of {"day_start":int, "day_end":int, "multiplier":float}
    phase_schedule: list[dict] = field(default_factory=list)

    @classmethod
    def from_yaml(cls, path: str) -> "StressScenario":
        with open(path) as f:
            d = yaml.safe_load(f)
        return cls(**d)

    @classmethod
    def from_dict(cls, d: dict) -> "StressScenario":
        return cls(**d)


# ---------------------------------------------------------------------------
# Monte Carlo engine
# ---------------------------------------------------------------------------

@dataclass
class StressResult:
    scenario_name: str
    horizon_days: int
    # Stressed daily outflow paths: shape (n_sims, horizon_days)
    outflow_paths: np.ndarray
    # Point forecast (unstressed) daily net flow: shape (horizon_days,)
    baseline_flow: np.ndarray
    # Segment balance snapshots at t=0
    segment_balances: dict[str, float]

    @property
    def cumulative_outflow_paths(self) -> np.ndarray:
        """Cumulative stressed outflow (negative = outflow). shape (n_sims, horizon)."""
        return self.outflow_paths.cumsum(axis=1)

    @property
    def net_stressed_paths(self) -> np.ndarray:
        """Baseline flow + stressed shock: shape (n_sims, horizon)."""
        return self.baseline_flow[np.newaxis, :] + self.outflow_paths


class MonteCarloStressEngine:
    """
    Applies a StressScenario to a baseline forecast and segment balances
    to produce a simulated stressed outflow distribution.
    """

    SEGMENTS = ["demand_deposits", "savings", "time_deposits", "brokered_deposits"]
    # Deposit beta maps rate shock → additional runoff for rate-sensitive segments
    RATE_SENSITIVITY: dict[str, float] = {
        "demand_deposits":  0.0010,   # 10 bps shock → 0.10 % additional daily runoff
        "savings":          0.0015,
        "time_deposits":    0.0030,   # most sensitive at renewal
        "brokered_deposits":0.0040,
    }

    def __init__(self, n_simulations: int = 2000, seed: int = 42) -> None:
        self.n_simulations = n_simulations
        self.rng = np.random.default_rng(seed)

    def run(
        self,
        scenario: StressScenario,
        baseline_forecast: np.ndarray,      # shape (horizon,) — net flow in $ mm
        segment_balances: dict[str, float], # current balance per segment in $ mm
        horizon_days: Optional[int] = None,
    ) -> StressResult:
        """
        Parameters
        ----------
        baseline_forecast   : point forecast of daily net cash flow ($ mm)
        segment_balances    : snapshot of balances at stress-scenario t=0
        horizon_days        : override scenario.horizon_days if provided
        """
        H = horizon_days or scenario.horizon_days
        H = min(H, len(baseline_forecast))
        baseline = baseline_forecast[:H]

        # Build per-day runoff rate matrix (n_sims, H)
        outflow_paths = self._simulate_outflow_paths(scenario, segment_balances, H)

        return StressResult(
            scenario_name=scenario.name,
            horizon_days=H,
            outflow_paths=outflow_paths,
            baseline_flow=baseline,
            segment_balances=segment_balances,
        )

    # ------------------------------------------------------------------
    def _simulate_outflow_paths(
        self,
        scenario: StressScenario,
        segment_balances: dict[str, float],
        H: int,
    ) -> np.ndarray:
        """
        Simulate n_simulations × H stressed daily outflow arrays.

        Correlation structure: brokered_deposits and demand_deposits share
        a Cholesky-decomposed covariance so high brokered stress co-occurs
        with high demand stress (ρ = scenario.runoff_correlation).

        For uncorrelated segments (savings, time_deposits) we draw
        independent log-normal shocks.
        """
        N = self.n_simulations
        outflow = np.zeros((N, H))

        # Cholesky correlation for (brokered, demand) pair
        rho = np.clip(scenario.runoff_correlation, -0.99, 0.99)
        cov2 = np.array([[1.0, rho], [rho, 1.0]])
        L = np.linalg.cholesky(cov2)

        for h in range(H):
            phase_mult = self._phase_multiplier(scenario, h)

            # Correlated shocks for brokered + demand (standard normal)
            z = self.rng.standard_normal((N, 2)) @ L.T  # shape (N, 2)

            for seg_idx, seg in enumerate(self.SEGMENTS):
                base_bal = segment_balances.get(seg, 0.0)
                if base_bal <= 0:
                    continue

                base_runoff = scenario.segment_runoffs.get(seg, 0.0)
                # Rate shock adds to runoff for sensitive segments
                rate_addon = self.RATE_SENSITIVITY[seg] * (scenario.rate_shock_bps / 100.0)
                mean_runoff = (base_runoff + rate_addon) * phase_mult

                if mean_runoff <= 0:
                    continue

                # Log-normal shock: mean=mean_runoff, CoV=scenario.runoff_vol
                vol = scenario.runoff_vol
                mu_ln = np.log(max(mean_runoff, 1e-9)) - 0.5 * np.log(1 + vol**2)
                sigma_ln = np.sqrt(np.log(1 + vol**2))

                if seg == "brokered_deposits":
                    shock_raw = z[:, 0]
                elif seg == "demand_deposits":
                    shock_raw = z[:, 1]
                else:
                    shock_raw = self.rng.standard_normal(N)

                # Convert standard normal → log-normal runoff rate
                runoff_rate = np.exp(mu_ln + sigma_ln * shock_raw)
                runoff_rate = np.clip(runoff_rate, 0, 0.5)  # cap at 50 % daily loss

                # Outflow = −runoff_rate × balance (negative = cash out)
                outflow[:, h] -= runoff_rate * base_bal

        return outflow

    @staticmethod
    def _phase_multiplier(scenario: StressScenario, day: int) -> float:
        """
        Return the phase-schedule multiplier for a given day index.
        Phases allow early-stage vs. late-stage stress severity.
        """
        for phase in scenario.phase_schedule:
            if phase["day_start"] <= day <= phase["day_end"]:
                return float(phase["multiplier"])
        return 1.0
