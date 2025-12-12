from __future__ import annotations

import math
from typing import Dict, Tuple

from .params import Numerics

SQRT2 = math.sqrt(2.0)


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / SQRT2))


def d1_d2(S: float, K: float, r: float, sigma: float, T: float) -> Tuple[float, float]:
    vol_sqrtT = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrtT
    d2 = d1 - vol_sqrtT
    return d1, d2


def _intrinsic_zero_vol(S: float, K: float, r: float, T: float) -> Dict[str, float]:
    """Deterministic-forward limit (sigma -> 0)."""
    if T <= 0.0:
        C = max(S - K, 0.0)
        P = max(K - S, 0.0)
        dC = 1.0 if S > K else (0.0 if S < K else 0.5)
        dP = -1.0 if S < K else (0.0 if S > K else -0.5)
        return dict(C=C, P=P, dC_dS=dC, dP_dS=dP, gamma=0.0)

    K_disc = K * math.exp(-r * T)
    C = max(S - K_disc, 0.0)
    P = max(K_disc - S, 0.0)
    dC = 1.0 if S > K_disc else (0.0 if S < K_disc else 0.5)
    dP = dC - 1.0
    return dict(C=C, P=P, dC_dS=dC, dP_dS=dP, gamma=0.0)


def bs_call_put_price_delta_gamma(S: float, K: float, r: float, sigma: float, T: float, num: Numerics) -> Dict[str, float]:
    if T <= num.eps_T or sigma <= 0.0 or S <= 0.0 or K <= 0.0:
        return _intrinsic_zero_vol(S, K, r, max(T, 0.0))

    d1, d2 = d1_d2(S, K, r, sigma, T)
    Nd1 = norm_cdf(d1)
    Nd2 = norm_cdf(d2)
    Nmd1 = norm_cdf(-d1)
    Nmd2 = norm_cdf(-d2)

    C = S * Nd1 - K * math.exp(-r * T) * Nd2
    P = K * math.exp(-r * T) * Nmd2 - S * Nmd1

    pdf_d1 = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    gamma = pdf_d1 / (S * sigma * math.sqrt(T))

    dC = Nd1
    dP = Nd1 - 1.0
    return dict(C=C, P=P, dC_dS=dC, dP_dS=dP, gamma=gamma)


def bs_straddle_price_delta_gamma(S: float, K: float, r: float, sigma: float, T: float, num: Numerics) -> Dict[str, float]:
    d = bs_call_put_price_delta_gamma(S, K, r, sigma, T, num)
    return dict(price=d["C"] + d["P"], delta=d["dC_dS"] + d["dP_dS"], gamma=2.0 * d["gamma"])
