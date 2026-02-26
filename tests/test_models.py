"""Tests for data models. These should pass immediately — models are complete."""

import pytest
from pricer.models import MarketData, OptionContract


class TestMarketData:
    def test_create_valid(self):
        m = MarketData(futures_price=72.50, rate=0.05, volatility=0.3)
        assert m.futures_price == 72.50
        assert m.rate == 0.05
        assert m.volatility == 0.3

    def test_immutable(self):
        m = MarketData(futures_price=72.50, rate=0.05, volatility=0.3)
        with pytest.raises(AttributeError):
            m.futures_price = 80.0  # type: ignore

    def test_negative_futures_raises(self):
        with pytest.raises(ValueError):
            MarketData(futures_price=-10.0, rate=0.05, volatility=0.3)

    def test_negative_vol_raises(self):
        with pytest.raises(ValueError):
            MarketData(futures_price=72.50, rate=0.05, volatility=-0.1)

    def test_zero_vol_allowed(self):
        m = MarketData(futures_price=72.50, rate=0.05, volatility=0.0)
        assert m.volatility == 0.0


class TestOptionContract:
    def test_create_call(self):
        c = OptionContract(strike=75.0, expiry=0.5, option_type="call")
        assert c.option_type == "call"

    def test_create_put(self):
        c = OptionContract(strike=70.0, expiry=0.5, option_type="put")
        assert c.option_type == "put"

    def test_invalid_type_raises(self):
        with pytest.raises(ValueError):
            OptionContract(strike=75.0, expiry=0.5, option_type="straddle")

    def test_negative_strike_raises(self):
        with pytest.raises(ValueError):
            OptionContract(strike=-75.0, expiry=0.5, option_type="call")

    def test_zero_expiry_raises(self):
        with pytest.raises(ValueError):
            OptionContract(strike=75.0, expiry=0.0, option_type="call")
