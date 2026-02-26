"""Monte Carlo simulation engines for futures options (Black-76 framework).

The core idea: we can't solve most option prices analytically (with a formula).
Instead, we simulate thousands of possible future price paths, compute the
payoff for each, and average them. Law of Large Numbers guarantees convergence.

In Black-76, futures prices have ZERO drift under the risk-neutral measure.
This is the key difference from Black-Scholes:
  - Black-Scholes (equities): drift = (r - 0.5*sigma^2) * dt
  - Black-76 (futures):       drift = -0.5 * sigma^2 * dt

Why zero drift? A futures contract costs nothing to enter (no upfront payment),
so under risk-neutral pricing, its expected return is zero. The -0.5*sigma^2
term is the Ito correction (convexity adjustment), not a "real" drift.

Architecture:
    SimulationEngine (abstract) — defines the interface
        └── GBMEngine — Geometric Brownian Motion price paths (for futures)

Key Python concepts:
    - ABC (Abstract Base Class): defines methods subclasses MUST implement
    - Generator: yields values one at a time instead of building a giant list
      This keeps memory usage constant regardless of how many paths you simulate
    - Type hints: Generator[np.ndarray, None, None] means "yields arrays, no send, no return"
"""

from abc import ABC, abstractmethod
from typing import Generator

import numpy as np

from pricer.models import MarketData, OptionContract


class SimulationEngine(ABC):
    """Abstract base for all Monte Carlo simulation engines.

    Subclasses must implement:
        - generate_paths(): how to simulate price movements
        - payoff(): how to compute the option value from a price path
    """

    def __init__(self, market: MarketData, contract: OptionContract) -> None:
        self.market = market
        self.contract = contract

    @abstractmethod
    def generate_paths(self, n_paths: int, n_steps: int) -> Generator[np.ndarray, None, None]:
        """Yield price paths one at a time.

        Each path is a 1D numpy array of length (n_steps + 1),
        starting from the current futures price.

        Why a generator instead of a matrix?
        - 1M paths x 252 steps x 8 bytes = 2GB as a matrix
        - As a generator, peak memory = 1 path = ~2KB
        """
        ...

    @abstractmethod
    def payoff(self, path: np.ndarray) -> float:
        """Compute the option payoff for a single simulated price path.

        Args:
            path: Array of prices from start to expiry

        Returns:
            The raw payoff (not discounted). Zero if the option expires worthless.
        """
        ...

    def price(self, n_paths: int = 100_000, n_steps: int = 252) -> dict:
        """Run the Monte Carlo simulation and return pricing results.

        This is the main method. It:
        1. Generates price paths via generate_paths()
        2. Computes the payoff for each path
        3. Averages and discounts to get the present value

        The discount factor exp(-r*T) converts future value to present value.
        In Black-76, this is the ONLY place the risk-free rate appears —
        it doesn't affect the simulation dynamics, only the final discounting.

        Args:
            n_paths: Number of simulated paths (more = more accurate, slower)
            n_steps: Time steps per path (252 = trading days in a year)

        Returns:
            Dict with "price", "std_error", and "n_paths"
        """
        payoffs = []
        for path in self.generate_paths(n_paths, n_steps):
            payoffs.append(self.payoff(path))

        payoffs_arr = np.array(payoffs)
        discount = np.exp(-self.market.rate * self.contract.expiry)

        price = float(discount * payoffs_arr.mean())
        std_error = float(discount * payoffs_arr.std() / np.sqrt(n_paths))

        return {
            "price": price,
            "std_error": std_error,
            "n_paths": n_paths,
        }


class GBMEngine(SimulationEngine):
    """Geometric Brownian Motion for futures prices (Black-76).

    The math (don't worry, the code is simpler than the notation):

    Each time step, the futures price moves by:
        F(t+1) = F(t) * exp[(-0.5 * sigma^2) * dt + sigma * sqrt(dt) * Z]

    Where:
        sigma = volatility
        dt = time step size
        Z = random draw from N(0,1) — the "randomness"

    CRITICAL DIFFERENCE from Black-Scholes:
        - Black-Scholes drift: (r - 0.5*sigma^2)*dt  — includes risk-free rate
        - Black-76 drift:      -0.5*sigma^2*dt        — NO risk-free rate

    The -0.5*sigma^2 term is the "Ito correction" (or convexity adjustment).
    Without it, your price expectations will be biased upward. This is a
    mathematical artifact of working in log space — not an economic drift.
    """

    def generate_paths(self, n_paths: int, n_steps: int) -> Generator[np.ndarray, None, None]:
        """Generate GBM price paths for a futures contract."""
        dt = self.contract.expiry / n_steps
        drift = (-0.5 * self.market.volatility ** 2) * dt
        diffusion = self.market.volatility * np.sqrt(dt)

        for n in range(n_paths):
            log_returns = drift + diffusion * np.random.standard_normal(n_steps)
            cumulative_product = np.exp(np.cumsum(log_returns))
            futures_price = np.insert(self.market.futures_price * cumulative_product, 0, self.market.futures_price)
            yield futures_price

    def payoff(self, path: np.ndarray) -> float:
        """Compute payoff — subclasses override this for specific option types."""
        raise NotImplementedError("Use EuropeanEngine or AsianEngine, not GBMEngine directly")
