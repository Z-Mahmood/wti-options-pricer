"""Tests for option payoff implementations (Black-76 framework).

These test that your EuropeanEngine and AsianEngine produce correct prices
by comparing against the Black-76 analytical solution.
"""

import numpy as np
import pytest

from pricer.models import MarketData, OptionContract
from pricer.payoffs import EuropeanEngine, AsianEngine
from pricer.black76 import black76_price


# WTI crude oil futures — typical commodity market parameters
MARKET = MarketData(futures_price=72.50, rate=0.05, volatility=0.30)


class TestEuropeanCall:
    """European call option tests on commodity futures."""

    def test_atm_call(self):
        """At-the-money call: strike == futures price."""
        contract = OptionContract(strike=72.50, expiry=0.5, option_type="call")
        engine = EuropeanEngine(MARKET, contract)
        result = engine.price(n_paths=200_000, n_steps=252)

        b76_price = black76_price(MARKET, contract)
        assert result["price"] == pytest.approx(b76_price, rel=0.02), (
            f"MC price {result['price']:.4f} vs Black-76 price {b76_price:.4f}"
        )

    def test_itm_call(self):
        """In-the-money call: strike < futures price."""
        contract = OptionContract(strike=65.0, expiry=0.5, option_type="call")
        engine = EuropeanEngine(MARKET, contract)
        result = engine.price(n_paths=200_000, n_steps=252)

        b76_price = black76_price(MARKET, contract)
        assert result["price"] == pytest.approx(b76_price, rel=0.02)

    def test_otm_call(self):
        """Out-of-the-money call: strike > futures price."""
        contract = OptionContract(strike=85.0, expiry=0.5, option_type="call")
        engine = EuropeanEngine(MARKET, contract)
        result = engine.price(n_paths=200_000, n_steps=252)

        b76_price = black76_price(MARKET, contract)
        assert result["price"] == pytest.approx(b76_price, rel=0.05)

    def test_call_is_positive(self):
        """Option prices should always be non-negative."""
        contract = OptionContract(strike=72.50, expiry=0.5, option_type="call")
        engine = EuropeanEngine(MARKET, contract)
        result = engine.price(n_paths=50_000)
        assert result["price"] > 0


class TestEuropeanPut:
    """European put option tests on commodity futures."""

    def test_atm_put(self):
        contract = OptionContract(strike=72.50, expiry=0.5, option_type="put")
        engine = EuropeanEngine(MARKET, contract)
        result = engine.price(n_paths=200_000, n_steps=252)

        b76_price = black76_price(MARKET, contract)
        assert result["price"] == pytest.approx(b76_price, rel=0.02)

    def test_put_call_parity(self):
        """Put-call parity for Black-76: C - P = e^(-rT) * (F - K).

        This differs from Black-Scholes parity (C - P = S - K*e^(-rT))
        because in Black-76 both sides are discounted.

        This is a model-independent relationship. If it doesn't hold,
        something is fundamentally wrong.
        """
        call_contract = OptionContract(strike=72.50, expiry=0.5, option_type="call")
        put_contract = OptionContract(strike=72.50, expiry=0.5, option_type="put")

        call_engine = EuropeanEngine(MARKET, call_contract)
        put_engine = EuropeanEngine(MARKET, put_contract)

        call_price = call_engine.price(n_paths=200_000, n_steps=252)["price"]
        put_price = put_engine.price(n_paths=200_000, n_steps=252)["price"]

        # Black-76 put-call parity: C - P = e^(-rT) * (F - K)
        lhs = call_price - put_price
        discount = np.exp(-MARKET.rate * call_contract.expiry)
        rhs = discount * (MARKET.futures_price - call_contract.strike)

        assert lhs == pytest.approx(rhs, abs=0.5), (
            f"Put-call parity violated: C-P={lhs:.4f}, e^(-rT)*(F-K)={rhs:.4f}"
        )


class TestAsianOption:
    """Asian option tests — common in commodity markets."""

    def test_asian_cheaper_than_european(self):
        """Asian options should be cheaper than European (averages reduce volatility).

        This is especially relevant for commodity markets where Asian options
        are used for monthly/quarterly price averaging.
        """
        contract = OptionContract(strike=72.50, expiry=0.5, option_type="call")

        european = EuropeanEngine(MARKET, contract)
        asian = AsianEngine(MARKET, contract)

        eu_price = european.price(n_paths=100_000, n_steps=252)["price"]
        as_price = asian.price(n_paths=100_000, n_steps=252)["price"]

        assert as_price < eu_price, (
            f"Asian ({as_price:.4f}) should be cheaper than European ({eu_price:.4f})"
        )

    def test_asian_is_positive(self):
        contract = OptionContract(strike=72.50, expiry=0.5, option_type="call")
        engine = AsianEngine(MARKET, contract)
        result = engine.price(n_paths=50_000)
        assert result["price"] > 0
