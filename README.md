# Cross-Asset ETF Momentum Rotation Backtest

A quantitative cross-asset ETF rotation backtest engine built with **Python (Pandas / NumPy / AKShare)** and an interactive standalone HTML report.

> **Live Interactive Report:** Enable GitHub Pages on `main` branch (`/root`) to view `index.html`.

## Strategy & Methodology
- **Universe:** CSI 300 (`510300.SH`), ChiNext (`159915.SZ`), Hang Seng Tech (`513180.SH`), Nasdaq 100 (`513100.SH`), Gold (`518880.SH`), plus China Treasury Bond ETF (`511010.SH`) as defensive cash/bond parking when all risky assets exhibit negative momentum.
- **Signal:** 20-day risk-adjusted momentum (`Return / Annualized Volatility`), rebalanced every 5 trading days.
- **Execution & Friction:** Strict `T+1` execution (zero look-ahead bias) with `10 bps` one-way (`20 bps` round-trip) transaction cost and slippage deducted on every rebalance.
- **Validation:** In-Sample vs. Out-of-Sample (`2024–2026`) split + 15-cell parameter sensitivity grid (`Lookback x Rebalance Frequency`).

## Real Market Data Backtest Highlights (via AKShare / Sina)
- **Full Sample:** `+309.48%` total return | `30.75%` CAGR | `1.27` Sharpe | `-19.67%` Max Drawdown
- **Out-of-Sample (2024–2026):** `+153.78%` total return | `39.11%` CAGR | `1.46` Sharpe | `-19.67%` Max Drawdown

## Quick Start
```bash
python3 -m pip install akshare pandas numpy
python3 etf_backtest.py --mode live
```
