from __future__ import annotations

import math
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from mjd.params import MarketParams, ModelParams, Numerics
from mjd.paths import gbm_path, merton_jump_diffusion_path, clock_times
from mjd.hedging import run_delta_hedge_straddle, straddle_price, straddle_price_delta_gamma, time_to_maturity_years
from mjd.metrics import summarize


def format_time_axis(ax):
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=1))
    ax.grid(True, alpha=0.25)
    ax.margins(x=0.01)


def plot_prices_and_greeks(S, times, K, params, bs_mp, mj_mp, num, title):
    n = len(S) - 1
    T = np.array([time_to_maturity_years(params, t, num) for t in range(n + 1)])

    bs = np.array([straddle_price_delta_gamma("bs", S[t], K, T[t], bs_mp, num)["price"] for t in range(n + 1)])
    mj = np.array([straddle_price_delta_gamma("merton", S[t], K, T[t], mj_mp, num)["price"] for t in range(n + 1)])

    bs_d = np.array([straddle_price_delta_gamma("bs", S[t], K, T[t], bs_mp, num)["delta"] for t in range(n + 1)])
    mj_d = np.array([straddle_price_delta_gamma("merton", S[t], K, T[t], mj_mp, num)["delta"] for t in range(n + 1)])

    bs_g = np.array([straddle_price_delta_gamma("bs", S[t], K, T[t], bs_mp, num)["gamma"] for t in range(n + 1)])
    mj_g = np.array([straddle_price_delta_gamma("merton", S[t], K, T[t], mj_mp, num)["gamma"] for t in range(n + 1)])

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    axes[0].plot(times, bs, label="Straddle (BS)")
    axes[0].plot(times, mj, label="Straddle (Merton)")
    axes[0].set_title(f"{title}: Straddle price"); axes[0].set_ylabel("Price"); format_time_axis(axes[0]); axes[0].legend()

    axes[1].plot(times, bs_d, label="Δ (BS)")
    axes[1].plot(times, mj_d, label="Δ (Merton)")
    axes[1].set_title(f"{title}: Delta"); axes[1].set_ylabel("Delta"); format_time_axis(axes[1]); axes[1].legend()

    axes[2].plot(times, bs_g, label="Γ (BS)")
    axes[2].plot(times, mj_g, label="Γ (Merton)")
    axes[2].set_title(f"{title}: Gamma"); axes[2].set_ylabel("Gamma"); axes[2].set_xlabel("Time"); format_time_axis(axes[2]); axes[2].legend()
    plt.tight_layout()
    plt.show()

    # diffs
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    axes[0].plot(times, mj - bs); axes[0].set_title(f"{title}: Merton − BS (price)"); axes[0].set_ylabel("ΔPrice"); format_time_axis(axes[0])
    axes[1].plot(times, mj_d - bs_d); axes[1].set_title("Merton − BS (delta)"); axes[1].set_ylabel("ΔDelta"); format_time_axis(axes[1])
    axes[2].plot(times, mj_g - bs_g); axes[2].set_title("Merton − BS (gamma)"); axes[2].set_ylabel("ΔGamma"); axes[2].set_xlabel("Time"); format_time_axis(axes[2])
    plt.tight_layout()
    plt.show()


def run_case(params: MarketParams, K: float, seed: int, truth: str, num: Numerics, forced_idx=None, forced_log=None):
    bs_mp = ModelParams(r=params.r, sigma=params.sigma, lam=0.0, muJ=0.0, deltaJ=0.0)
    mj_mp = ModelParams(r=params.r, sigma=params.sigma, lam=params.lam, muJ=params.muJ, deltaJ=params.deltaJ)

    T0 = params.T_days / 252.0
    init_prem = straddle_price("bs", params.S0, K, T0, bs_mp, num)  # common initial premium

    if truth == "gbm":
        _, S, jumps = gbm_path(params, seed=seed)
        mtm_model = "bs"
        mtm_mp = bs_mp
    else:
        _, S, jumps = merton_jump_diffusion_path(params, seed=seed, forced_jump_at_idx=forced_idx, forced_jump_logsize=forced_log)
        mtm_model = "merton"
        mtm_mp = mj_mp

    times = clock_times(len(S))
    res_bs = run_delta_hedge_straddle(S, times, params, "bs", bs_mp, mtm_model, mtm_mp, init_prem, K, rebalance_every=1, num=num)
    res_mj = run_delta_hedge_straddle(S, times, params, "merton", mj_mp, mtm_model, mtm_mp, init_prem, K, rebalance_every=1, num=num)

    return S, times, jumps, res_bs, res_mj, bs_mp, mj_mp


def mc_jump_day(params: MarketParams, K: float, n_paths: int, seed0: int, forced_idx=None, forced_log=None, rebalance_every: int = 1):
    rng = np.random.default_rng(seed0)
    num = Numerics()
    bs_mp = ModelParams(r=params.r, sigma=params.sigma, lam=0.0, muJ=0.0, deltaJ=0.0)
    mj_mp = ModelParams(r=params.r, sigma=params.sigma, lam=params.lam, muJ=params.muJ, deltaJ=params.deltaJ)
    T0 = params.T_days / 252.0
    init_prem = straddle_price("bs", params.S0, K, T0, bs_mp, num)

    pnl_bs = np.zeros(n_paths)
    pnl_mj = np.zeros(n_paths)

    for i in range(n_paths):
        seed_i = int(rng.integers(0, 2**31 - 1))
        _, S, _ = merton_jump_diffusion_path(params, seed=seed_i, forced_jump_at_idx=forced_idx, forced_jump_logsize=forced_log)
        times = clock_times(len(S))
        res_bs = run_delta_hedge_straddle(S, times, params, "bs", bs_mp, "merton", mj_mp, init_prem, K, rebalance_every, num)
        res_mj = run_delta_hedge_straddle(S, times, params, "merton", mj_mp, "merton", mj_mp, init_prem, K, rebalance_every, num)
        pnl_bs[i] = res_bs.final_pnl
        pnl_mj[i] = res_mj.final_pnl

    s_bs = summarize(pnl_bs)
    s_mj = summarize(pnl_mj)
    print(f"[MC Jump Day] n={n_paths} cadence={rebalance_every}")
    print(f"  Hedge=BS     mean={s_bs.mean: .6f} std={s_bs.std: .6f} ES95={s_bs.es95: .6f}")
    print(f"  Hedge=Merton mean={s_mj.mean: .6f} std={s_mj.std: .6f} ES95={s_mj.es95: .6f}")

    plt.figure(figsize=(10, 5))
    plt.hist(pnl_bs, bins=50, alpha=0.6, label="Hedge=BS")
    plt.hist(pnl_mj, bins=50, alpha=0.6, label="Hedge=Merton")
    plt.title("End-of-day P&L distribution (jump-diffusion truth)")
    plt.xlabel("P&L"); plt.ylabel("Frequency"); plt.grid(True, alpha=0.25); plt.legend()
    plt.tight_layout()
    plt.show()

    return s_bs, s_mj


def frequency_study(params: MarketParams, K: float, n_paths: int, forced_idx=None, forced_log=None):
    cadences = [1, 3, 6]
    es_bs, es_mj = [], []
    for c in cadences:
        s_bs, s_mj = mc_jump_day(params, K, n_paths=n_paths, seed0=123, forced_idx=forced_idx, forced_log=forced_log, rebalance_every=c)
        es_bs.append(s_bs.es95)
        es_mj.append(s_mj.es95)

    plt.figure(figsize=(8, 4))
    plt.plot(cadences, es_bs, marker="o", label="Hedge=BS")
    plt.plot(cadences, es_mj, marker="o", label="Hedge=Merton")
    plt.title("Hedging-frequency study: ES95 vs re-hedge cadence")
    plt.xlabel("Cadence (bars)")
    plt.ylabel("ES95 (more negative = worse)")
    plt.grid(True, alpha=0.3); plt.legend(frameon=False)
    plt.tight_layout()
    plt.show()


def main():
    os.makedirs("figures", exist_ok=True)

    params = MarketParams(S0=100.0, r=0.05, sigma=0.20, T_days=1.0, steps=78, lam=3.0, muJ=+0.012, deltaJ=0.02)
    num = Numerics()
    K = params.S0

    forced_idx = 39
    forced_log = math.log(1.12)  # log-space forced jump size

    # Market A: GBM truth
    S, times, jumps, res_bs, res_mj, bs_mp, mj_mp = run_case(params, K, seed=2025, truth="gbm", num=num)
    plt.figure(figsize=(11, 4))
    plt.plot(times, S, lw=2, label="GBM")
    plt.title("Market A: Underlying")
    plt.ylabel("S"); format_time_axis(plt.gca()); plt.legend(); plt.tight_layout(); plt.show()

    plt.figure(figsize=(11, 4))
    plt.plot(res_bs.times, res_bs.pnl, label="P&L (Hedge=BS, Truth=BS)")
    plt.plot(res_mj.times, res_mj.pnl, label="P&L (Hedge=Merton≡BS, Truth=BS)")
    plt.title("Market A: Short straddle delta-hedged P&L")
    plt.ylabel("P&L"); format_time_axis(plt.gca()); plt.legend(); plt.tight_layout(); plt.show()

    plot_prices_and_greeks(S, times, K, params, bs_mp, mj_mp, num, "Market A")

    # Market B: Jump-diffusion truth
    S, times, jumps, res_bs, res_mj, bs_mp, mj_mp = run_case(params, K, seed=2026, truth="merton", num=num, forced_idx=forced_idx, forced_log=forced_log)
    plt.figure(figsize=(11, 4))
    plt.plot(times, S, lw=2, label="Merton JDM")
    for j in jumps:
        plt.axvline(times[j + 1], alpha=0.35, linestyle="--")
    plt.title("Market B: Underlying (jump times marked)")
    plt.ylabel("S"); format_time_axis(plt.gca()); plt.legend(); plt.tight_layout(); plt.show()

    plt.figure(figsize=(11, 4))
    plt.plot(res_bs.times, res_bs.pnl, label="P&L (Hedge=BS, Truth=Merton)")
    plt.plot(res_mj.times, res_mj.pnl, label="P&L (Hedge=Merton, Truth=Merton)")
    for j in jumps:
        plt.axvline(times[j + 1], alpha=0.35, linestyle="--")
    plt.title("Market B: Short straddle delta-hedged P&L")
    plt.ylabel("P&L"); format_time_axis(plt.gca()); plt.legend(); plt.tight_layout(); plt.show()

    plot_prices_and_greeks(S, times, K, params, bs_mp, mj_mp, num, "Market B")

    # Monte Carlo tail risk + cadence study
    mc_jump_day(params, K, n_paths=2000, seed0=7, forced_idx=forced_idx, forced_log=forced_log, rebalance_every=1)
    frequency_study(params, K, n_paths=600, forced_idx=forced_idx, forced_log=forced_log)


if __name__ == "__main__":
    main()
