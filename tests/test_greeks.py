"""Tests for Greeks computation (Black-76 framework).

These compare your finite-difference Greeks against Black-76 analytical Greeks.
They will FAIL until you implement compute_greeks().
"""

import pytest

from pricer.models import MarketData, OptionContract
from pricer.payoffs import EuropeanEngine
from pricer.greeks import compute_greeks
from pricer.black76 import black76_greeks


# WTI crude ATM call
MARKET = MarketData(futures_price=72.50, rate=0.05, volatility=0.30)
CONTRACT = OptionContract(strike=72.50, expiry=0.5, option_type="call")


class TestGreeks:
    """Compare finite-difference Greeks to analytical Black-76 values."""

    def test_delta(self):
        mc_greeks = compute_greeks(EuropeanEngine, MARKET, CONTRACT, n_paths=100_000)
        b76_greeks = black76_greeks(MARKET, CONTRACT)
        assert mc_greeks["delta"] == pytest.approx(b76_greeks["delta"], abs=0.03)

    def test_gamma(self):
        mc_greeks = compute_greeks(EuropeanEngine, MARKET, CONTRACT, n_paths=100_000)
        b76_greeks = black76_greeks(MARKET, CONTRACT)
        assert mc_greeks["gamma"] == pytest.approx(b76_greeks["gamma"], abs=0.005)

    def test_vega(self):
        mc_greeks = compute_greeks(EuropeanEngine, MARKET, CONTRACT, n_paths=100_000)
        b76_greeks = black76_greeks(MARKET, CONTRACT)
        assert mc_greeks["vega"] == pytest.approx(b76_greeks["vega"], abs=2.0)

    def test_theta(self):
        mc_greeks = compute_greeks(EuropeanEngine, MARKET, CONTRACT, n_paths=100_000)
        b76_greeks = black76_greeks(MARKET, CONTRACT)
        assert mc_greeks["theta"] == pytest.approx(b76_greeks["theta"], abs=0.05)

    def test_returns_base_price(self):
        mc_greeks = compute_greeks(EuropeanEngine, MARKET, CONTRACT, n_paths=50_000)
        assert "base_price" in mc_greeks
        assert mc_greeks["base_price"] > 0
