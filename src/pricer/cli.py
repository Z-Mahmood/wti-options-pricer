"""Command-line interface for the commodity options pricer.

Usage:
    pricer price --strike 75 --expiry 0.5 --type call
    pricer price --futures 72.50 --strike 75 --vol 0.3 --rate 0.05 --expiry 0.5 --type call
    pricer converge --futures 72.50 --strike 75 --vol 0.3 --rate 0.05 --expiry 0.5
    pricer greeks --futures 72.50 --strike 75 --vol 0.3 --rate 0.05 --expiry 0.5
"""

import click

from pricer.models import MarketData, OptionContract
from pricer.payoffs import EuropeanEngine
from pricer.black76 import black76_price
from pricer.greeks import compute_greeks
from pricer.convergence import convergence_analysis, plot_convergence
from pricer.market_data import fetch_wti_price, fetch_wti_implied_vol


def _resolve_market_inputs(
    futures: float | None, vol: float | None, rate: float
) -> MarketData:
    """Resolve futures price and volatility, auto-fetching if not provided."""
    if futures is None:
        futures = fetch_wti_price()
        click.echo(f"  Live WTI:   ${futures:.2f} (auto-fetched)")
    if vol is None:
        vol = fetch_wti_implied_vol()
        click.echo(f"  OVX IV:     {vol:.1%} (auto-fetched)")
    return MarketData(futures_price=futures, rate=rate, volatility=vol)


@click.group()
def main() -> None:
    """Black-76 Monte Carlo Options Pricer for commodity futures."""
    pass


@main.command()
@click.option("--futures", type=float, default=None, help="Futures price (auto-fetches WTI if omitted)")
@click.option("--strike", type=float, required=True, help="Option strike price")
@click.option("--vol", type=float, default=None, help="Volatility (auto-fetches OVX implied vol if omitted)")
@click.option("--rate", type=float, default=0.05, help="Risk-free rate")
@click.option("--expiry", type=float, default=1.0, help="Time to expiry (years)")
@click.option("--type", "option_type", type=click.Choice(["call", "put"]), default="call")
@click.option("--paths", type=int, default=100_000, help="Number of simulation paths")
def price(
    futures: float | None,
    strike: float,
    vol: float | None,
    rate: float,
    expiry: float,
    option_type: str,
    paths: int,
) -> None:
    """Price a European option on a futures contract via Monte Carlo."""
    market = _resolve_market_inputs(futures, vol, rate)
    contract = OptionContract(strike=strike, expiry=expiry, option_type=option_type)
    engine = EuropeanEngine(market, contract)
    result = engine.price(n_paths=paths)
    analytical = black76_price(market, contract)

    click.echo(f"MC Price:     ${result['price']:.4f}")
    click.echo(f"Black-76:     ${analytical:.4f}")


@main.command()
@click.option("--futures", type=float, default=None, help="Futures price (auto-fetches WTI if omitted)")
@click.option("--strike", type=float, required=True)
@click.option("--vol", type=float, default=None, help="Volatility (auto-fetches OVX implied vol if omitted)")
@click.option("--rate", type=float, default=0.05)
@click.option("--expiry", type=float, default=1.0)
@click.option("--type", "option_type", type=click.Choice(["call", "put"]), default="call")
@click.option("--max-paths", type=int, default=500_000)
@click.option("--save", type=str, default=None, help="Save plot to file")
def converge(
    futures: float | None,
    strike: float,
    vol: float | None,
    rate: float,
    expiry: float,
    option_type: str,
    max_paths: int,
    save: str | None,
) -> None:
    """Run convergence analysis and plot results."""
    market = _resolve_market_inputs(futures, vol, rate)
    contract = OptionContract(strike=strike, expiry=expiry, option_type=option_type)
    engine = EuropeanEngine(market, contract)
    results = convergence_analysis(engine, max_paths=max_paths)
    plot_convergence(results, reference_price=black76_price(market, contract), save_path=save)

@main.command()
@click.option("--futures", type=float, default=None, help="Futures price (auto-fetches WTI if omitted)")
@click.option("--strike", type=float, required=True)
@click.option("--vol", type=float, default=None, help="Volatility (auto-fetches OVX implied vol if omitted)")
@click.option("--rate", type=float, default=0.05)
@click.option("--expiry", type=float, default=1.0)
@click.option("--type", "option_type", type=click.Choice(["call", "put"]), default="call")
def greeks(
    futures: float | None,
    strike: float,
    vol: float | None,
    rate: float,
    expiry: float,
    option_type: str,
) -> None:
    """Compute option Greeks via finite differences."""
    market = _resolve_market_inputs(futures, vol, rate)
    contract = OptionContract(strike=strike, expiry=expiry, option_type=option_type)
    greeks = compute_greeks(EuropeanEngine, market, contract)

    click.echo(f"Delta:        {greeks['delta']:.4f}")
    click.echo(f"Gamma:        {greeks['gamma']:.6f}")
    click.echo(f"Vega:         {greeks['vega']:.4f}")
    click.echo(f"Theta:        {greeks['theta']:.4f}")
