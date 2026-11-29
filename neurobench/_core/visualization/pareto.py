"""Pareto frontier analysis and trade-off plots."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Sequence

from neurobench._core.exceptions import VisualizationError
from neurobench._core.results.aggregation import BenchmarkResults

try:  # pragma: no cover - import guard
    from neurobench._core.visualization.plots import MATPLOTLIB_AVAILABLE, _save, _require_matplotlib

    if MATPLOTLIB_AVAILABLE:
        import matplotlib.pyplot as plt
    else:  # pragma: no cover
        plt = None  # type: ignore[assignment]
except Exception:  # pragma: no cover
    MATPLOTLIB_AVAILABLE = False
    plt = None  # type: ignore[assignment]

    def _require_matplotlib() -> None:  # type: ignore[misc]
        raise VisualizationError("matplotlib is required for visualisation")

    def _save(fig, path, dpi):  # type: ignore[misc]
        return None

_COLORS = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf")


@dataclasses.dataclass
class ParetoPoint:
    """One configuration positioned on two objectives."""

    name: str
    x: float
    y: float
    on_frontier: bool


def pareto_points(
    results: BenchmarkResults,
    *,
    x: str = "latency_ms",
    y: str = "accuracy",
    maximize: Sequence[str] = ("accuracy",),
) -> list[ParetoPoint]:
    """Compute the Pareto frontier for the ``x``/``y`` objective pair."""
    frontier = set(results.pareto_front(x=x, y=y, maximize=maximize))
    points: list[ParetoPoint] = []
    for result in results:
        x_value = getattr(result, x)
        y_value = getattr(result, y)
        if x_value is None or y_value is None:
            continue
        points.append(
            ParetoPoint(
                name=result.name,
                x=float(x_value),
                y=float(y_value),
                on_frontier=result.name in frontier,
            )
        )
    return points


def pareto_table(
    results: BenchmarkResults,
    *,
    x: str = "latency_ms",
    y: str = "accuracy",
    maximize: Sequence[str] = ("accuracy",),
) -> list[dict[str, Any]]:
    """Return a serialisable table of Pareto points (useful for reports)."""
    return [
        {"model": point.name, x: point.x, y: point.y, "pareto_optimal": point.on_frontier}
        for point in pareto_points(results, x=x, y=y, maximize=maximize)
    ]


def plot_pareto(
    results: BenchmarkResults,
    path: str | Path | None = None,
    *,
    x: str = "latency_ms",
    y: str = "accuracy",
    maximize: Sequence[str] = ("accuracy",),
    xlabel: str | None = None,
    ylabel: str | None = None,
    dpi: int = 150,
):
    """Scatter models on the ``x``/``y`` plane and connect the frontier.

    Parameters
    ----------
    results:
        Aggregated benchmark results.
    path:
        Optional output image path.
    x, y:
        ModelResult attributes used as coordinates.
    maximize:
        Objectives where higher is better; all others are minimised.
    xlabel, ylabel:
        Axis labels; derived from ``x``/``y`` when omitted.
    """
    _require_matplotlib()
    points = pareto_points(results, x=x, y=y, maximize=maximize)
    if not points:
        raise VisualizationError(f"No models recorded both {x!r} and {y!r} measurements")

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    minimised = []
    for index, point in enumerate(points):
        ax.scatter(
            point.x,
            point.y,
            s=90,
            color=_COLORS[index % len(_COLORS)],
            edgecolor="black" if point.on_frontier else "white",
            linewidth=1.4,
            zorder=3,
        )
        ax.annotate(point.name, (point.x, point.y), textcoords="offset points", xytext=(6, 5), fontsize=9)
        if point.on_frontier:
            minimised.append(point)

    if len(minimised) >= 2:
        ordered = sorted(minimised, key=lambda p: p.x)
        ax.plot(
            [p.x for p in ordered],
            [p.y for p in ordered],
            linestyle="--",
            linewidth=1.2,
            color="#555555",
            label="Pareto frontier",
            zorder=2,
        )
        ax.legend(frameon=False)

    ax.set_xlabel(xlabel or x.replace("_", " "))
    ax.set_ylabel(ylabel or y.replace("_", " "))
    ax.set_title(f"Trade-off: {y.replace('_', ' ')} vs {x.replace('_', ' ')}")
    ax.grid(alpha=0.3)
    saved = _save(fig, path, dpi)
    return fig, saved


def plot_accuracy_latency(
    results: BenchmarkResults, path: str | Path | None = None, *, dpi: int = 150
):
    """Convenience wrapper for the accuracy vs latency Pareto plot."""
    return plot_pareto(
        results,
        path,
        x="latency_ms",
        y="accuracy",
        maximize=("accuracy",),
        xlabel="mean latency (ms)",
        ylabel="accuracy",
        dpi=dpi,
    )


def plot_accuracy_energy(
    results: BenchmarkResults, path: str | Path | None = None, *, dpi: int = 150
):
    """Convenience wrapper for the accuracy vs estimated energy Pareto plot."""
    return plot_pareto(
        results,
        path,
        x="estimated_energy_mj",
        y="accuracy",
        maximize=("accuracy",),
        xlabel="estimated energy (mJ)",
        ylabel="accuracy",
        dpi=dpi,
    )


__all__ = [
    "ParetoPoint",
    "pareto_points",
    "pareto_table",
    "plot_accuracy_energy",
    "plot_accuracy_latency",
    "plot_pareto",
]
