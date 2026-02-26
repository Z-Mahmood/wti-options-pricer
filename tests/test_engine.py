"""Tests for the GBM simulation engine (Black-76 framework).

These tests verify that your path generation is correct for futures contracts.
They will FAIL until you implement GBMEngine.generate_paths().
"""

import numpy as np
import pytest

from pricer.models import MarketData, OptionContract
from pricer.payoffs import EuropeanEngine


# Standard test fixture — ATM call on WTI crude oil future
# Typical WTI vol is 25-35%, higher than equity vol (~15-20%)
MARKET = MarketData(futures_price=72.50, rate=0.05, volatility=0.30)
CONTRACT = OptionContract(strike=72.50, expiry=0.5, option_type="call")


class TestGBMPaths:
    """Test that generated paths have the right properties."""

    def test_path_starts_at_futures_price(self):
        """Each path should start at the current futures price."""
        engine = EuropeanEngine(MARKET, CONTRACT)
        path = next(engine.generate_paths(n_paths=1, n_steps=10))
        assert path[0] == pytest.approx(MARKET.futures_price)

    def test_path_length(self):
        """Path should have n_steps + 1 elements (including start)."""
        engine = EuropeanEngine(MARKET, CONTRACT)
        path = next(engine.generate_paths(n_paths=1, n_steps=50))
        assert len(path) == 51

    def test_all_positive(self):
        """GBM paths should always be positive (it's a geometric process)."""
        engine = EuropeanEngine(MARKET, CONTRACT)
        for path in engine.generate_paths(n_paths=100, n_steps=252):
            assert np.all(path > 0), "GBM paths must be strictly positive"

    def test_correct_number_of_paths(self):
        """Generator should yield exactly n_paths paths."""
        engine = EuropeanEngine(MARKET, CONTRACT)
        paths = list(engine.generate_paths(n_paths=50, n_steps=10))
        assert len(paths) == 50

    def test_paths_are_random(self):
        """Different paths should generally differ (not all identical)."""
        engine = EuropeanEngine(MARKET, CONTRACT)
        paths = list(engine.generate_paths(n_paths=10, n_steps=50))
        finals = [p[-1] for p in paths]
        assert len(set(round(f, 2) for f in finals)) > 1

    def test_mean_drift(self):
        """Average final futures price should be close to F (zero drift in Black-76).

        This is the most important statistical test. In Black-76, futures have
        ZERO expected drift under risk-neutral pricing. So E[F_T] = F_0.

        If you accidentally use Black-Scholes drift (r - 0.5*sigma^2) instead of
        Black-76 drift (-0.5*sigma^2), this test will catch it — the mean will
        be biased upward by exp(r*T).
        """
        engine = EuropeanEngine(MARKET, CONTRACT)
        n_paths = 100_000
        finals = []
        for path in engine.generate_paths(n_paths=n_paths, n_steps=252):
            finals.append(path[-1])

        mean_final = np.mean(finals)
        # In Black-76, expected futures price = current futures price (zero drift)
        expected = MARKET.futures_price

        assert mean_final == pytest.approx(expected, rel=0.01), (
            f"Mean final price {mean_final:.2f} too far from expected {expected:.2f}. "
            "Check your drift: Black-76 drift should be -0.5*sigma^2*dt (no rate term!)"
        )
