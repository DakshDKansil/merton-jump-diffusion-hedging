from __future__ import annotations

import math
import datetime as dt
from dataclasses import dataclass
from typing import List

import numpy as np

from .params import MarketParams, ModelParams, Numerics
from .bs import bs_straddle_price_delta_gamma
from .merton import merton_straddle_price_delta_gamma

TRADING_DAYS = 252.0


@dataclass
class HedgeResult:
    times: List[dt.datetime]
    S: np.ndarray
    shares: np.ndarray
    cash: np.ndarray
    mtm: np.ndarray
    pnl: np.ndarray
    final_pnl: float
    label: str


def time_to_maturity_years(params: MarketParams, step_index: int, num: Numerics) -> float:
    remaining_steps = max(params.steps - step_index, 0)
    T = (remaining_steps / params.steps) * (params.T_days / TRADING_DAYS)
    return 0.0 if T < num.eps_T else T


def straddle_price_delta_gamma(model: str, S: float, K: float, T: float, mp: ModelParams, num: Numerics) -> dict:
    model = model.lower()
    if model == "bs" or (mp.lam == 0.0 and mp.muJ == 0.0 and mp.deltaJ == 0.0):
        return bs_straddle_price_delta_gamma(S, K, mp.r, mp.sigma, T, num)
    if model in {"merton", "mjd", "jump"}:
        return merton_straddle_price_delta_gamma(S, K, mp.r, T, mp.sigma, mp.lam, mp.muJ, mp.deltaJ, num)
    raise ValueError(f"Unknown model: {model}")


def straddle_price(model: str, S: float, K: float, T: float, mp: ModelParams, num: Numerics) -> float:
    return float(straddle_price_delta_gamma(model, S, K, T, mp, num)["price"])


def run_delta_hedge_straddle(
    S_path: np.ndarray,
    times: List[dt.datetime],
    params: MarketParams,
    hedge_model: str,
    hedge_mp: ModelParams,
    mtm_model: str,
    mtm_mp: ModelParams,
    initial_premium: float,
    K: float,
    rebalance_every: int,
    num: Numerics,
) -> HedgeResult:
    """Short 1x straddle; delta-hedged using hedge_model; MTM using mtm_model."""
    n = len(S_path) - 1
    dt_years = (params.T_days / TRADING_DAYS) / params.steps

    shares = np.zeros(n + 1, dtype=float)
    cash = np.zeros(n + 1, dtype=float)
    mtm = np.zeros(n + 1, dtype=float)
    pnl = np.zeros(n + 1, dtype=float)

    # t = 0 setup
    cash[0] = initial_premium
    T0 = time_to_maturity_years(params, 0, num)
    delta0 = float(straddle_price_delta_gamma(hedge_model, S_path[0], K, T0, hedge_mp, num)["delta"])
    shares[0] = delta0
    cash[0] -= shares[0] * S_path[0]

    mtm[0] = straddle_price(mtm_model, S_path[0], K, T0, mtm_mp, num)
    pnl[0] = cash[0] + shares[0] * S_path[0] - mtm[0]

    for t in range(n):
        # funding on cash
        cash[t] *= math.exp(params.r * dt_years)

        # MTM at t+1 under truth
        T_next = time_to_maturity_years(params, t + 1, num)
        mtm[t + 1] = straddle_price(mtm_model, S_path[t + 1], K, T_next, mtm_mp, num)

        # re-hedge at cadence
        if ((t + 1) % rebalance_every) == 0:
            target = float(straddle_price_delta_gamma(hedge_model, S_path[t + 1], K, T_next, hedge_mp, num)["delta"])
            d_shares = target - shares[t]
        else:
            d_shares = 0.0

        shares[t + 1] = shares[t] + d_shares
        cash[t + 1] = cash[t] - d_shares * S_path[t + 1]

        pnl[t + 1] = cash[t + 1] + shares[t + 1] * S_path[t + 1] - mtm[t + 1]

    payoff_T = abs(S_path[-1] - K)
    final_pnl = float(cash[-1] + shares[-1] * S_path[-1] - payoff_T)

    return HedgeResult(times=times, S=S_path, shares=shares, cash=cash, mtm=mtm, pnl=pnl, final_pnl=final_pnl,
                      label=f"Hedge={hedge_model.upper()}")
