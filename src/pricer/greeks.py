"""Option Greeks — sensitivity measures via finite differences.

Greeks tell you how much the option price changes when market parameters shift.
They're essential for hedging: if you know Delta, you know how many futures
contracts to hold to offset your option risk.

In commodity markets, Greeks are used daily by trading desks to manage
portfolios of hundreds of options across different expiries and strikes.

The method: "bump and reprice"
    1. Price the option normally → P
    2. Bump a parameter (e.g. futures_price + h) → P_up
    3. Bump the other way (e.g. futures_price - h) → P_down
    4. Greek = (P_up - P_down) / (2h)  (central finite difference)

This is numerically stable and works for ANY option type, even ones
with no analytical formula (like Asian options). That's the power of Monte Carlo.

Key Python concepts:
    - dataclasses.replace(): creates a copy with some fields changed
      (works because our models are frozen — can't modify in place)
    - Dictionary unpacking for clean return values
"""

from dataclasses import replace

import numpy as np

from pricer.models import MarketData, OptionContract
from pricer.engine import SimulationEngine


def compute_greeks(
    engine_class: type[SimulationEngine],
    market: MarketData,
    contract: OptionContract,
    n_paths: int = 50_000,
    bump_pct: float = 0.01,
) -> dict[str, float]:
    """Compute all Greeks using central finite differences.

    Args:
        engine_class: The engine class to use (e.g. EuropeanEngine)
        market: Current market conditions
        contract: Option specification
        n_paths: Paths per pricing run (lower = faster but noisier)
        bump_pct: Bump size as fraction of parameter (0.01 = 1%)

    Returns:
        Dict with keys: "delta", "gamma", "vega", "theta", "base_price"
    """
    # Common Random Numbers (CRN) variance reduction: resetting the seed before
    # each pricing run ensures identical random draws across scenarios, so the
    # finite-difference quotient reflects only the parameter bump — not MC noise.
    h = bump_pct * market.futures_price
    np.random.seed(42)
    base_price = engine_class(market, contract).price(n_paths=n_paths)["price"]

    market_up = replace(market, futures_price=market.futures_price + h)
    np.random.seed(42)
    price_up = engine_class(market_up, contract).price(n_paths=n_paths)["price"]

    market_down = replace(market, futures_price=market.futures_price - h)
    np.random.seed(42)
    price_down = engine_class(market_down, contract).price(n_paths=n_paths)["price"]

    delta = (price_up - price_down) / (2 * h)
    gamma = (price_up - 2 * base_price + price_down) / (h ** 2)

    h_vol = bump_pct * market.volatility
    vol_up = replace(market, volatility=market.volatility + h_vol)
    np.random.seed(42)
    price_vol_up = engine_class(vol_up, contract).price(n_paths=n_paths)["price"]

    vol_down = replace(market, volatility=market.volatility - h_vol)
    np.random.seed(42)
    price_vol_down = engine_class(vol_down, contract).price(n_paths=n_paths)["price"]

    vega = (price_vol_up - price_vol_down) / (2 * h_vol)

    dt = 1 / 252
    time_bumped = replace(contract, expiry=contract.expiry - dt)
    np.random.seed(42)
    price_time_bumped = engine_class(market, time_bumped).price(n_paths=n_paths)["price"]
    theta = price_time_bumped - base_price

    return {
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
        "base_price": base_price,
    }
