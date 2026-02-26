# WTI Options Pricer

Monte Carlo options pricing engine for WTI crude oil futures, built on the **Black-76** framework.

Simulates price paths using Geometric Brownian Motion, prices European and Asian options, computes Greeks via finite differences, and validates everything against closed-form Black-76 solutions. Optionally auto-fetches live WTI futures prices and OVX implied volatility.

## Features

- **Black-76 pricing model** — the industry standard for commodity futures options (not Black-Scholes)
- **Live market data** — auto-fetches WTI front-month price (CL=F) and OVX implied vol via yfinance
- **European & Asian options** — vanilla payoffs and path-dependent arithmetic averages
- **Greeks** — Delta, Gamma, Vega, Theta via central finite differences (works for any option type)
- **Convergence analysis** — interactive Plotly chart showing Monte Carlo convergence vs. analytical price
- **Memory-efficient** — generator-based path simulation (constant memory regardless of path count)
- **CLI interface** — price options, compute Greeks, and run convergence analysis from the terminal

## Quick Start

```bash
# Clone and install
git clone https://github.com/Z-Mahmood/wti-options-pricer.git
cd wti-options-pricer
pip install -e ".[dev]"

# Price a call option with live WTI data
pricer price --strike 70 --expiry 0.5

# Price with manual inputs
pricer price --futures 72.50 --strike 70 --vol 0.3 --rate 0.05 --expiry 0.5 --type call

# Compute Greeks
pricer greeks --strike 70 --expiry 0.5

# Run convergence analysis (opens interactive plot)
pricer converge --strike 70 --expiry 0.5
```

## Example Output

```
$ pricer price --strike 70 --expiry 0.5
  Live WTI:   $68.74 (auto-fetched)
  OVX IV:     37.8% (auto-fetched)
MC Price:     $5.2341
Black-76:     $5.2198
```

## Architecture

```mermaid
graph LR
    A[MarketData + OptionContract] --> B[SimulationEngine]
    B --> C[generate_paths]
    C -->|"100k paths"| D[payoff]
    D --> E["average + discount"]
    E --> F["{ price, std_error }"]
    G[Black-76 Analytical] --> H[Validation]
    F --> H

    subgraph Engines
        B --> B1[EuropeanEngine]
        B --> B2[AsianEngine]
    end
```

**Data flow:**
1. Market data (futures price, vol, rate) + contract spec (strike, expiry, type) go into the engine
2. `generate_paths()` simulates GBM price paths — yields one at a time to keep memory constant
3. `payoff()` computes the option value for each path (European = final price, Asian = average price)
4. Average all payoffs, discount to present value with `exp(-rT)`
5. Compare against the Black-76 closed-form solution to validate accuracy

## Project Structure

```
wti-options-pricer/
├── src/pricer/
│   ├── models.py         # MarketData and OptionContract dataclasses
│   ├── engine.py         # Abstract SimulationEngine + GBMEngine (Black-76 GBM)
│   ├── payoffs.py        # EuropeanEngine and AsianEngine payoff logic
│   ├── black76.py        # Analytical Black-76 solution (validation benchmark)
│   ├── greeks.py         # Greeks via finite differences (bump-and-reprice)
│   ├── convergence.py    # Convergence analysis and Plotly visualization
│   ├── market_data.py    # Live WTI price + OVX implied vol via yfinance
│   └── cli.py            # Click CLI (price, greeks, converge commands)
├── tests/
│   ├── test_models.py    # Data model validation tests
│   ├── test_engine.py    # GBM path generation + mean drift tests
│   ├── test_payoffs.py   # MC vs Black-76 accuracy + put-call parity
│   └── test_greeks.py    # Finite-difference vs analytical Greeks
└── pyproject.toml
```

## Why Black-76?

Black-Scholes prices options on spot assets (stocks). **Black-76** prices options on **futures contracts** — the standard in commodity markets (oil, gas, metals, power).

The key difference: futures have **zero drift** under risk-neutral pricing (no risk-free rate in the simulation). The rate only appears when discounting the final payoff to present value.

```
Black-Scholes drift: (r - 0.5 * sigma^2) * dt    # includes risk-free rate
Black-76 drift:      -0.5 * sigma^2 * dt          # NO risk-free rate
```

## Limitations

This pricer uses a **flat volatility** assumption — a single implied vol applied uniformly across all strikes and expiries. This is accurate for **at-the-money (ATM) options** where OVX implied vol is a good proxy, but will misprice deep in-the-money (ITM) or out-of-the-money (OTM) options where the **volatility smile/skew** is significant.

In production commodity desks, this is handled by:
- **SABR** (Stochastic Alpha Beta Rho) — models the vol smile as a function of strike, giving accurate prices across the full strike range
- **Local volatility** — calibrates a vol surface from market option prices
- **Stochastic volatility** (Heston, etc.) — models vol itself as a random process

This pricer is best suited for ATM/near-ATM pricing, convergence studies, and understanding Monte Carlo fundamentals. For a full vol-surface-aware pricer, SABR calibration would be the natural next step.

## Running Tests

```bash
pytest tests/ -v
```

29 tests validate Monte Carlo prices against Black-76 analytical solutions, including put-call parity and mean drift checks.

## Author

**Zain Mahmood** — [LinkedIn](https://www.linkedin.com/in/zain-mahmood-risk-data/) | [X/Twitter](https://x.com/zmahmood_x)

## License

MIT
