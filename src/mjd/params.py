from __future__ import annotations

from dataclasses import dataclass

@dataclass(frozen=True)
class MarketParams:
    S0: float = 100.0
    r: float = 0.0               # annual risk-free rate
    sigma: float = 0.20          # annual diffusion vol
    T_days: float = 1.0          # horizon in trading days (e.g., 1 day for 0DTE)
    steps: int = 78              # 5-min bars in 6.5h session
    lam: float = 3.0             # jump intensity (per day)
    muJ: float = -0.012          # mean log-jump
    deltaJ: float = 0.02         # std log-jump


@dataclass(frozen=True)
class ModelParams:
    r: float
    sigma: float
    lam: float
    muJ: float
    deltaJ: float


@dataclass(frozen=True)
class Numerics:
    eps_T: float = 1e-12         # floor for T -> 0 handling
    pn_tail: float = 1e-14       # Poisson weight cutoff for Merton mixture
