"""Convergence analysis — how many paths do you actually need?

Monte Carlo converges at O(1/sqrt(N)): double the paths, reduce error by ~30%.
This module lets you visualize that convergence and decide when "good enough" is good enough.

In practice, commodity trading desks run 50k-500k paths depending on the
option complexity. Vanilla European = fewer paths. Exotic path-dependent = more.

Key Python concepts:
    - np.geomspace: logarithmically spaced points (better than linspace for convergence plots)
    - plotly for interactive convergence charts
"""

import numpy as np
import plotly.graph_objects as go

from pricer.engine import SimulationEngine


def convergence_analysis(
    engine: SimulationEngine,
    max_paths: int = 500_000,
    checkpoints: int = 20,
) -> list[dict]:
    """Run simulation at increasing path counts and track convergence.

    Args:
        engine: A configured simulation engine
        max_paths: Maximum number of paths to simulate
        checkpoints: Number of data points to collect

    Returns:
        List of dicts, each with: n_paths, price, std_error, ci_lower, ci_upper
    """
    path_counts = np.geomspace(1000, max_paths, checkpoints, dtype=int)
    results = []

    for n in path_counts:
        result = engine.price(n_paths=int(n))
        price = result["price"]
        se = result["std_error"]
        results.append({
            "n_paths": int(n),
            "price": price,
            "std_error": se,
            "ci_lower": price - 1.96 * se,
            "ci_upper": price + 1.96 * se,
        })

    return results


def plot_convergence(
    results: list[dict],
    reference_price: float | None = None,
    title: str = "Monte Carlo Convergence",
    save_path: str | None = None,
) -> go.Figure:
    """Plot convergence of Monte Carlo price estimates.

    The plot shows:
        1. Price estimates (y-axis) vs number of paths (x-axis, LOG scale)
        2. 95% confidence interval as a shaded band
        3. If reference_price is given, a horizontal dashed line
           (the Black-76 analytical price for comparison)

    Args:
        results: Output from convergence_analysis()
        reference_price: Optional analytical price (e.g. Black-76) for comparison
        title: Plot title
        save_path: If given, save the figure to this path

    Returns:
        The plotly Figure object
    """
    n_paths = [r["n_paths"] for r in results]
    prices = [r["price"] for r in results]
    ci_lower = [r["ci_lower"] for r in results]
    ci_upper = [r["ci_upper"] for r in results]

    fig = go.Figure()

    # ci lower
    fig.add_trace(go.Scatter(
        x=n_paths, y=ci_lower,
        mode='lines', line=dict(width=0),
        showlegend=False,
    ))

    # ci upper
    fig.add_trace(go.Scatter(
        x=n_paths, y=ci_upper,
        mode='lines', line=dict(width=0),
        fill='tonexty', fillcolor='rgba(79, 195, 247, 0.3)',
        name='95% CI',
    ))

    # prices
    fig.add_trace(go.Scatter(
        x=n_paths, y=prices,
        mode='lines+markers',
        line=dict(color='#4fc3f7', width=2),
        name='MC Price',
    ))

    # reference line
    if reference_price is not None:
        fig.add_hline(
            y=reference_price, line_dash="dash",
            line_color="#ef5350",
            annotation_text=f"Black-76 = {reference_price:.4f}",
        )

    # layout
    fig.update_layout(
        title=title,
        xaxis_title="Number of Paths",
        xaxis_type="log",
        yaxis_title="Option Price ($)",
        template="plotly_dark",
    )

    if save_path is not None:
        fig.write_html(save_path)
    else:
        fig.show()

    return fig
