"""Data models for market state and option contracts.

These are immutable value objects — once created, they don't change.
This matters because a simulation might run millions of iterations,
and you don't want a bug accidentally mutating the market mid-run.

We use the Black-76 framework: options on FUTURES contracts (commodities,
energy, rates) rather than spot equities. The key input is the futures
price F, not the spot price S. This is the standard model for pricing
options on oil (WTI/Brent), natural gas (Henry Hub), power, and metals.

Key Python concepts:
  - @dataclass: auto-generates __init__, __repr__, __eq__
  - frozen=True: makes instances immutable (raises error on assignment)
  - slots=True: uses __slots__ instead of __dict__, saving ~40% memory per instance
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MarketData:
    """Snapshot of market conditions at a point in time.

    In Black-76, the primary input is the futures price, not spot.
    The futures price already incorporates storage costs, convenience
    yield, and interest rates — so we don't need to model carry.

    Attributes:
        futures_price: Current futures price (e.g. WTI Dec-25 = 72.50)
        rate: Risk-free discount rate, annualized (e.g. 5% = 0.05).
              Used ONLY for discounting payoffs to present value,
              NOT for drift (futures have zero drift under risk-neutral pricing).
        volatility: Implied volatility, annualized (e.g. 30% = 0.30).
                    Commodity vols are typically higher than equity vols.
    """

    futures_price: float
    rate: float
    volatility: float

    def __post_init__(self) -> None:
        if self.futures_price <= 0:
            raise ValueError(f"Futures price must be positive, got {self.futures_price}")
        if self.volatility < 0:
            raise ValueError(f"Volatility cannot be negative, got {self.volatility}")


@dataclass(frozen=True, slots=True)
class OptionContract:
    """Specification of an options contract on a futures contract.

    An option gives you the RIGHT (not obligation) to buy or sell
    a futures contract at a fixed price (strike) at a future date (expiry).

    - Call option: right to BUY the future at strike price
      Payoff = max(F_T - K, 0)

    - Put option: right to SELL the future at strike price
      Payoff = max(K - F_T, 0)

    In commodities, options typically expire shortly before the
    underlying futures contract expires (e.g. WTI options expire
    ~3 business days before the futures delivery month).

    Attributes:
        strike: The fixed price at which the option can be exercised
        expiry: Time to expiration in years (e.g. 6 months = 0.5)
        option_type: Either "call" or "put"
    """

    strike: float
    expiry: float
    option_type: str  # "call" or "put"

    def __post_init__(self) -> None:
        if self.strike <= 0:
            raise ValueError(f"Strike must be positive, got {self.strike}")
        if self.expiry <= 0:
            raise ValueError(f"Expiry must be positive, got {self.expiry}")
        if self.option_type not in ("call", "put"):
            raise ValueError(f"option_type must be 'call' or 'put', got '{self.option_type}'")
