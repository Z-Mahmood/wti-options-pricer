"""Live market data fetching for WTI crude oil futures.

Uses yfinance to pull the current WTI front-month futures price (CL=F)
and implied volatility from the CBOE Oil VIX (^OVX). No API key needed.
"""

import yfinance as yf


def fetch_wti_price() -> float:
    """Fetch the latest WTI crude oil futures price.

    Returns:
        Current front-month WTI futures price.

    Raises:
        RuntimeError: If the price cannot be fetched (network issues, API down, etc.)
    """
    try:
        ticker = yf.Ticker("CL=F")
        hist = ticker.history(period="5d")
        if hist.empty:
            raise RuntimeError("No price data returned for WTI futures (CL=F)")
        return float(hist["Close"].iloc[-1])
    except Exception as e:
        if isinstance(e, RuntimeError):
            raise
        raise RuntimeError(f"Failed to fetch WTI price: {e}") from e


def fetch_wti_implied_vol() -> float:
    """Fetch WTI implied volatility from the CBOE Oil VIX (^OVX).

    OVX measures the market's expectation of 30-day WTI crude oil volatility,
    derived from options prices — the same methodology as VIX for equities.
    This is the correct vol input for pricing options (forward-looking),
    unlike realized/historical vol (backward-looking).

    Returns:
        Annualized implied volatility as a decimal (e.g. 0.59 = 59%).

    Raises:
        RuntimeError: If OVX data cannot be fetched.
    """
    try:
        ovx = yf.Ticker("^OVX")
        hist = ovx.history(period="5d")
        if hist.empty:
            raise RuntimeError("No data returned for OVX (^OVX)")
        return float(hist["Close"].iloc[-1] / 100)
    except Exception as e:
        if isinstance(e, RuntimeError):
            raise
        raise RuntimeError(f"Failed to fetch OVX implied vol: {e}") from e
