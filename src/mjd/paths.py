from __future__ import annotations

import math
import datetime as dt
from typing import Optional, Tuple, List

import numpy as np

from .params import MarketParams

TRADING_DAYS = 252.0


def gbm_path(params: MarketParams, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Risk-neutral GBM path over params.T_days with params.steps."""
    rng = np.random.default_rng(seed)
    n = params.steps
    S = np.empty(n + 1, dtype=float)
    S[0] = params.S0

    dt_years = (params.T_days / TRADING_DAYS) / n
    drift = params.r
    vol = params.sigma

    for t in range(n):
        z = rng.standard_normal()
        S[t + 1] = S[t] * math.exp((drift - 0.5 * vol * vol) * dt_years + vol * math.sqrt(dt_years) * z)

    times = np.linspace(0.0, params.T_days, n + 1)  # in trading-day units
    return times, S, []


def merton_jump_diffusion_path(
    params: MarketParams,
    seed: Optional[int] = None,
    forced_jump_at_idx: Optional[int] = None,
    forced_jump_logsize: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Merton jump-diffusion (risk-neutral) with lognormal jumps.

    forced_jump_logsize is in log-space (i.e., additive to log S).
    """
    rng = np.random.default_rng(seed)
    n = params.steps
    S = np.empty(n + 1, dtype=float)
    S[0] = params.S0

    dt_days = params.T_days / n
    dt_years = (params.T_days / TRADING_DAYS) / n

    lam, muJ, dJ = params.lam, params.muJ, params.deltaJ
    kappa = math.exp(muJ + 0.5 * dJ * dJ) - 1.0
    drift = params.r - lam * kappa
    vol = params.sigma

    jump_steps: List[int] = []

    for t in range(n):
        z = rng.standard_normal()
        diff = (drift - 0.5 * vol * vol) * dt_years + vol * math.sqrt(dt_years) * z

        N = rng.poisson(lam * dt_days)
        y = 0.0
        if N > 0:
            # sum of N iid Normal(muJ, dJ) is Normal(N*muJ, sqrt(N)*dJ)
            y += rng.normal(loc=N * muJ, scale=math.sqrt(N) * dJ)

        if forced_jump_at_idx is not None and t == forced_jump_at_idx:
            y += (rng.normal(muJ, dJ) if forced_jump_logsize is None else forced_jump_logsize)
            N += 1

        if N > 0:
            jump_steps.append(t)

        S[t + 1] = S[t] * math.exp(diff + y)

    times = np.linspace(0.0, params.T_days, n + 1)
    return times, S, jump_steps


def clock_times(
    n_points: int,
    start: dt.datetime = dt.datetime(2024, 1, 1, 9, 30),
    step_minutes: int = 5,
) -> List[dt.datetime]:
    delta = dt.timedelta(minutes=step_minutes)
    return [start + i * delta for i in range(n_points)]
