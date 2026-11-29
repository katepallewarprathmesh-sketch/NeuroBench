"""Comparison plots generated from benchmark results.

Matplotlib is an optional dependency: importing this module succeeds without it
and every plotting function raises :class:`VisualizationError` with an install
hint when the backend is missing.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from neurobench._core.exceptions import VisualizationError
from neurobench._core.results.aggregation import BenchmarkResults, ModelResult

try:  # pragma: no cover - import guard
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    MATPLOTLIB_AVAILABLE = True
except Exception:  # pragma: no cover - matplotlib missing
    plt = None  # type: ignore[assignment]
    MATPLOTLIB_AVAILABLE = False

#: Colour-cycle used consistently across every figure.
_COLORS = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf")


@dataclasses.dataclass
class FigureHandle:
    """A generated figure and its optional saved location."""

    title: str
    path: Path | None
    figure: Any = None

    def close(self) -> None:
        if self.figure is not None and plt is not None:
            plt.close(self.figure)


def _require_matplotlib() -> None:
    if not MATPLOTLIB_AVAILABLE:
        raise VisualizationError(
            "matplotlib is required for visualisation; install it with "
            "`pip install neurobench[viz]`."
        )


def _save(fig, path: str | Path | None, dpi: int) -> Path | None:
    if path is None:
        return None
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(destination, dpi=dpi)
    return destination


def _values(results: Iterable[ModelResult], attr: str) -> list[tuple[str, float | None]]:
    return [(result.name, getattr(result, attr)) for result in results]


def _bar_plot(
    values: Sequence[tuple[str, float | None]],
    *,
    title: str,
    ylabel: str,
    path: str | Path | None,
    dpi: int,
    errors: bool = False,
) -> FigureHandle:
    _require_matplotlib()
    names = [name for name, _ in values]
    numbers = [value if value is not None else 0.0 for _, value in values]

    fig, ax = plt.subplots(figsize=(max(5.0, 1.6 * len(names) + 2), 3.8))
    positions = np.arange(len(names))
    bars = ax.bar(positions, numbers, color=_COLORS[: len(names)])
    ax.set_xticks(positions)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    for bar, value in zip(bars, numbers):
        if errors:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                "error",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#b00020",
            )
            continue
        label = f"{value:.4g}" if value else ""
        if label:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                label,
                ha="center",
                va="bottom",
                fontsize=8,
            )
    saved = _save(fig, path, dpi)
    return FigureHandle(title=title, path=saved, figure=fig)


# --------------------------------------------------------------- public API
def plot_accuracy(
    results: BenchmarkResults,
    path: str | Path | None = None,
    *,
    dpi: int = 150,
) -> FigureHandle:
    """Bar chart comparing classification accuracy across models."""
    return _bar_plot(
        _values(results, "accuracy"),
        title="Classification accuracy",
        ylabel="accuracy",
        path=path,
        dpi=dpi,
        errors=True,
    )


def plot_latency(
    results: BenchmarkResults,
    path: str | Path | None = None,
    *,
    dpi: int = 150,
) -> FigureHandle:
    """Grouped bars of mean and 95th percentile inference latency."""
    _require_matplotlib()
    names = [result.name for result in results]
    means = [result.latency_ms or 0.0 for result in results]
    p95 = [result.latency_p95_ms or 0.0 for result in results]

    fig, ax = plt.subplots(figsize=(max(5.0, 1.8 * len(names) + 2), 3.8))
    positions = np.arange(len(names))
    width = 0.38
    ax.bar(positions - width / 2, means, width, label="mean", color=_COLORS[0])
    ax.bar(positions + width / 2, p95, width, label="p95", color=_COLORS[1])
    ax.set_xticks(positions)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("latency (ms)")
    ax.set_title("Inference latency")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    saved = _save(fig, path, dpi)
    return FigureHandle(title="Inference latency", path=saved, figure=fig)


def plot_memory(
    results: BenchmarkResults,
    path: str | Path | None = None,
    *,
    dpi: int = 150,
) -> FigureHandle:
    """Stacked bars splitting parameter memory from runtime state memory."""
    _require_matplotlib()
    names = [result.name for result in results]
    parameter_mb = [result.memory.get("parameter_bytes", 0) / 2**20 for result in results]
    state_mb = [result.memory.get("state_bytes", 0) / 2**20 for result in results]

    fig, ax = plt.subplots(figsize=(max(5.0, 1.6 * len(names) + 2), 3.8))
    positions = np.arange(len(names))
    ax.bar(positions, parameter_mb, 0.55, label="parameters", color=_COLORS[0])
    ax.bar(positions, state_mb, 0.55, bottom=parameter_mb, label="runtime state", color=_COLORS[2])
    ax.set_xticks(positions)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("memory (MiB)")
    ax.set_title("Model memory footprint")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    saved = _save(fig, path, dpi)
    return FigureHandle(title="Model memory footprint", path=saved, figure=fig)


def plot_spike_activity(
    results: BenchmarkResults,
    path: str | Path | None = None,
    *,
    dpi: int = 150,
) -> FigureHandle:
    """Spike count, firing rate and spike density for spiking models."""
    _require_matplotlib()
    spiking = [result for result in results if result.activity]
    if not spiking:
        raise VisualizationError("No spiking models recorded activity metrics to plot")

    names = [result.name for result in spiking]
    spikes = [float(result.activity.get("spikes_per_neuron", 0.0)) for result in spiking]
    rates = [float(result.activity.get("firing_rate", 0.0)) for result in spiking]
    density = [float(result.activity.get("spike_density", 0.0)) for result in spiking]

    fig, axes = plt.subplots(1, 3, figsize=(max(8.0, 2.6 * len(names) + 4), 3.6))
    for ax, values, title in zip(
        axes,
        (spikes, rates, density),
        ("spikes / neuron", "firing rate (spike/neuron/step)", "spike density"),
    ):
        positions = np.arange(len(names))
        ax.bar(positions, values, color=_COLORS[: len(names)])
        ax.set_xticks(positions)
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Spiking activity", fontsize=12)
    saved = _save(fig, path, dpi)
    return FigureHandle(title="Spiking activity", path=saved, figure=fig)


def plot_temporal_activity(
    results: BenchmarkResults,
    path: str | Path | None = None,
    *,
    dpi: int = 150,
) -> FigureHandle:
    """Spike count per simulation timestep for each spiking model."""
    _require_matplotlib()
    spiking = [result for result in results if result.activity and result.activity.get("per_timestep")]
    if not spiking:
        raise VisualizationError("No per-timestep activity recorded to plot")

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for index, result in enumerate(spiking):
        per_step = np.asarray(result.activity["per_timestep"], dtype=np.float64)
        ax.plot(
            np.arange(per_step.size),
            per_step,
            marker="o",
            markersize=3,
            color=_COLORS[index % len(_COLORS)],
            label=result.name,
        )
    ax.set_xlabel("timestep")
    ax.set_ylabel("spikes")
    ax.set_title("Temporal spike activity")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    saved = _save(fig, path, dpi)
    return FigureHandle(title="Temporal spike activity", path=saved, figure=fig)


def plot_energy(
    results: BenchmarkResults,
    path: str | Path | None = None,
    *,
    dpi: int = 150,
) -> FigureHandle:
    """Estimated inference energy per model (model-based estimates only)."""
    values = _values(results, "estimated_energy_mj")
    return _bar_plot(
        values,
        title="Estimated inference energy (model-based)",
        ylabel="energy (mJ, estimated)",
        path=path,
        dpi=dpi,
        errors=True,
    )


def plot_all(results: BenchmarkResults, directory: str | Path, *, dpi: int = 150) -> dict[str, Path]:
    """Render every applicable figure into ``directory`` and return their paths.

    Figures that cannot be produced (for example spike activity when no spiking
    model was benchmarked) are skipped rather than raising.
    """
    _require_matplotlib()
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    jobs = {
        "accuracy": plot_accuracy,
        "latency": plot_latency,
        "memory": plot_memory,
        "spike_activity": plot_spike_activity,
        "temporal_activity": plot_temporal_activity,
        "energy": plot_energy,
    }
    produced: dict[str, Path] = {}
    for name, plotter in jobs.items():
        try:
            handle = plotter(results, destination / f"{name}.png", dpi=dpi)
        except VisualizationError:
            continue
        if handle.path is not None:
            produced[name] = handle.path
        handle.close()
    return produced


__all__ = [
    "FigureHandle",
    "MATPLOTLIB_AVAILABLE",
    "plot_accuracy",
    "plot_all",
    "plot_energy",
    "plot_latency",
    "plot_memory",
    "plot_spike_activity",
    "plot_temporal_activity",
]
