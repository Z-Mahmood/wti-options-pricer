"""Option payoff implementations for futures options (Black-76).

Each option type defines how the payoff is calculated from a price path.
The engine handles simulation; these classes handle the "what's it worth?" question.

European options: payoff depends ONLY on the final futures price
Asian options: payoff depends on the AVERAGE futures price along the path

Asian options are particularly common in commodity markets — oil producers
often hedge with Asian options because their revenue depends on the average
price over a delivery period, not a single day's closing price.

Key Python concept:
    Inheritance — EuropeanEngine inherits path generation from GBMEngine,
    only overrides the payoff() method. This is the Open/Closed Principle:
    open for extension (new payoff types), closed for modification (engine stays the same).
"""

import numpy as np

from pricer.engine import GBMEngine


class EuropeanEngine(GBMEngine):
    """European option on a futures contract — payoff depends on final price only.

    Call payoff: max(F_T - K, 0)  — you profit if final futures price > strike
    Put payoff:  max(K - F_T, 0)  — you profit if final futures price < strike

    F_T = final futures price (last element of path)
    K = strike price
    """

    def payoff(self, path: np.ndarray) -> float:
        """Compute European option payoff."""
        final_price = path[-1]
        strike = self.contract.strike
        if self.contract.option_type == "call":
            return max(final_price - strike, 0)
        elif self.contract.option_type == "put":
            return max(strike - final_price, 0)


class AsianEngine(GBMEngine):
    """Asian option on a futures contract — payoff depends on AVERAGE price.

    Same as European, but uses the arithmetic mean of all prices
    instead of just the final price. This makes them cheaper (averages
    are less volatile than endpoints) and harder to manipulate.

    Asian options are the workhorse of commodity hedging:
    - An oil producer selling 1M barrels over a month cares about the
      average price that month, not the price on one specific day
    - A gas utility buying for winter delivery hedges with Asian options
      over the Nov-Mar delivery window

    Call payoff: max(avg_price - K, 0)
    Put payoff:  max(K - avg_price, 0)
    """

    def payoff(self, path: np.ndarray) -> float:
        """Compute Asian option payoff."""
        avg_price = path.mean()
        strike = self.contract.strike
        if self.contract.option_type == "call":
            return max(avg_price - strike, 0)
        elif self.contract.option_type == "put":
            return max(strike - avg_price, 0)
