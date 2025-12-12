from __future__ import annotations

import math
from typing import Dict

from .params import Numerics
from .bs import bs_call_put_price_delta_gamma


def merton_call_put_price_delta_gamma(
    S: float,
    K: float,
    r: float,
    T: float,
    sigma: float,
    lam: float,
    muJ: float,
    deltaJ: float,
    num: Numerics,
    Nmax: int = 50,
) -> Dict[str, float]:
    """Merton mixture approximation: sum over Poisson jump counts."""
    if T <= num.eps_T or S <= 0.0 or K <= 0.0:
        # fall back to deterministic-forward intrinsic via BS helper at sigma<=0
        return bs_call_put_price_delta_gamma(S, K, r, 0.0, max(T, 0.0), num)

    lamT = lam * T
    pn = math.exp(-lamT)  # P(N=0)

    C = P = 0.0
    dC_sum = dP_sum = 0.0
    gamma_sum = 0.0

    for n in range(0, Nmax + 1):
        if n > 0:
            pn *= lamT / n
        # conditional scaling in S and sigma given N=n (lognormal jump sizes)
        S_n = S * math.exp(n * muJ)
        sigma_n_sq = sigma * sigma + (n * deltaJ * deltaJ) / T
        sigma_n = math.sqrt(max(sigma_n_sq, 0.0))

        bs = bs_call_put_price_delta_gamma(S_n, K, r, sigma_n, T, num)
        c = math.exp(n * muJ)  # dS_n/dS

        C += pn * bs["C"]
        P += pn * bs["P"]
        dC_sum += pn * (bs["dC_dS"] * c)
        dP_sum += pn * (bs["dP_dS"] * c)
        gamma_sum += pn * (bs["gamma"] * c * c)

        if pn < num.pn_tail:
            break

    return dict(C=C, P=P, dC_dS=dC_sum, dP_dS=dP_sum, gamma=gamma_sum)


def merton_straddle_price_delta_gamma(
    S: float,
    K: float,
    r: float,
    T: float,
    sigma: float,
    lam: float,
    muJ: float,
    deltaJ: float,
    num: Numerics,
    Nmax: int = 50,
) -> Dict[str, float]:
    d = merton_call_put_price_delta_gamma(S, K, r, T, sigma, lam, muJ, deltaJ, num, Nmax=Nmax)
    return dict(price=d["C"] + d["P"], delta=d["dC_dS"] + d["dP_dS"], gamma=2.0 * d["gamma"])
