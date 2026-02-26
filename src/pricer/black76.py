"""Black-76 analytical solution — your validation benchmark.

Black-76 (Fischer Black, 1976) gives the EXACT price for European options
on futures contracts. It's the standard model for commodity options
(oil, gas, metals, power) and interest rate options (caps, floors, swaptions).

The key difference from Black-Scholes:
  - Black-Scholes uses spot price S with drift r (risk-free rate)
  - Black-76 uses futures price F with ZERO drift
    (futures already price in carry costs, so no additional drift needed)

Your Monte Carlo prices should converge to these values. If they don't,
you have a bug in your simulation.

This file is COMPLETE — no TODOs. Use it to validate your Monte Carlo results.
"""

import numpy as np
from scipy.stats import norm

from pricer.models import MarketData, OptionContract


def black76_price(market: MarketData, contract: OptionContract) -> float:
    """Compute the Black-76 analytical price for a European option on a future.

    Formula:
        Call = e^(-rT) * [F*N(d1) - K*N(d2)]
        Put  = e^(-rT) * [K*N(-d2) - F*N(-d1)]

    Where:
        d1 = [ln(F/K) + (sigma^2/2)*T] / (sigma*sqrt(T))
        d2 = d1 - sigma*sqrt(T)

    Note: unlike Black-Scholes, there's no 'r' in the d1 numerator.
    The rate only appears in the discount factor e^(-rT).

    Only works for European options. Asian options have no closed-form solution,
    which is exactly why Monte Carlo is valuable.
    """
    F = market.futures_price
    K = contract.strike
    T = contract.expiry
    r = market.rate
    sigma = market.volatility

    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    discount = np.exp(-r * T)

    if contract.option_type == "call":
        price = discount * (F * norm.cdf(d1) - K * norm.cdf(d2))
    else:
        price = discount * (K * norm.cdf(-d2) - F * norm.cdf(-d1))

    return float(price)


def black76_greeks(market: MarketData, contract: OptionContract) -> dict[str, float]:
    """Compute analytical Greeks for validation against your finite-difference Greeks.

    Black-76 Greeks differ from Black-Scholes because the underlying
    is a futures contract, not a spot asset:
      - Delta: sensitivity to futures price (not spot)
      - Vega: same concept, but commodity vols behave differently
      - Theta: includes discount factor treatment
    """
    F = market.futures_price
    K = contract.strike
    T = contract.expiry
    r = market.rate
    sigma = market.volatility

    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    discount = np.exp(-r * T)

    # Greeks
    gamma = discount * norm.pdf(d1) / (F * sigma * np.sqrt(T))
    vega = discount * F * norm.pdf(d1) * np.sqrt(T)

    if contract.option_type == "call":
        delta = discount * norm.cdf(d1)
        theta = (
            -discount * F * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
            + r * black76_price(market, contract)
        )
    else:
        delta = -discount * norm.cdf(-d1)
        theta = (
            -discount * F * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
            + r * black76_price(market, contract)
        )

    return {
        "delta": float(delta),
        "gamma": float(gamma),
        "vega": float(vega),
        "theta": float(theta / 252),  # per trading day
    }
