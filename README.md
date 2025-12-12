# Delta-Neutral Hedging under Merton Jump Diffusion
This project studies the performance of discrete-time delta-neutral hedging strategies in markets with discontinuous price dynamics. In particular, it compares classical Black–Scholes hedging against jump-aware hedging in a Merton (1976) jump-diffusion setting.

## Overview
- Simulates asset price paths under:
  - Black–Scholes (GBM)
  - Merton jump-diffusion with Poisson-driven log-price jumps
- Prices European options and straddles using:
  - Black–Scholes formulas
  - Merton’s mixture representation
- Implements discrete-time delta hedging along simulated paths
- Evaluates hedging performance via replication error and tail-risk metrics (ES95)

The experiments highlight systematic breakdowns of Black–Scholes hedging in the presence of jumps and improved left-tail behavior when using jump-aware Greeks.

## Implementation
- Monte Carlo path simulation for GBM and jump-diffusion models
- Analytical pricing and delta computation for BS and Merton models
- Discrete rebalancing delta-hedge engine with configurable cadence
- Tail-risk evaluation using Monte Carlo sampling of terminal P&L

The code is organized as a small research-oriented Python package (`src/` layout), with a runnable demo script to reproduce the core results.

## Running the demo
From the project root:
pip install -e .
python scripts/run_demo.py

This runs a representative hedging experiment and prints summary statistics; plots are generated if enabled in the script.

## References:
- R. C. Merton, Option Pricing When Underlying Stock Returns Are Discontinuous, Journal of Financial Economics, 1976.