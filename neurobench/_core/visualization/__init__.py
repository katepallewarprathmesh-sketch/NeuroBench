"""Visualisation layer: comparison plots and Pareto analysis."""

from __future__ import annotations

from neurobench._core.visualization.pareto import (
    ParetoPoint,
    pareto_points,
    pareto_table,
    plot_accuracy_energy,
    plot_accuracy_latency,
    plot_pareto,
)
from neurobench._core.visualization.plots import (
    FigureHandle,
    MATPLOTLIB_AVAILABLE,
    plot_accuracy,
    plot_all,
    plot_energy,
    plot_latency,
    plot_memory,
    plot_spike_activity,
    plot_temporal_activity,
)

__all__ = [
    "FigureHandle",
    "MATPLOTLIB_AVAILABLE",
    "ParetoPoint",
    "pareto_points",
    "pareto_table",
    "plot_accuracy",
    "plot_accuracy_energy",
    "plot_accuracy_latency",
    "plot_all",
    "plot_energy",
    "plot_latency",
    "plot_memory",
    "plot_pareto",
    "plot_spike_activity",
    "plot_temporal_activity",
]
