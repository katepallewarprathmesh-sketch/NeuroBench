"""Tests for comparison plots and Pareto analysis."""

from __future__ import annotations

from pathlib import Path

import pytest

matplotlib = pytest.importorskip("matplotlib")

from neurobench._core.exceptions import VisualizationError
from neurobench._core.results.aggregation import BenchmarkResults, ModelResult
from neurobench._core.visualization.pareto import (
    pareto_points,
    pareto_table,
    plot_accuracy_energy,
    plot_accuracy_latency,
    plot_pareto,
)
from neurobench._core.visualization.plots import (
    plot_accuracy,
    plot_all,
    plot_energy,
    plot_latency,
    plot_memory,
    plot_spike_activity,
    plot_temporal_activity,
)


def _results(with_snn: bool = True) -> BenchmarkResults:
    ann = ModelResult(
        name="ANN",
        kind="ann",
        classification={"accuracy": 0.9},
        latency={"mean_ms": 2.0, "p95_ms": 3.0},
        memory={"parameter_bytes": 4000, "state_bytes": 100},
        energy={"total_mj": 0.02},
    )
    models = {"ANN": ann}
    if with_snn:
        snn = ModelResult(
            name="SNN",
            kind="snn",
            classification={"accuracy": 0.95},
            latency={"mean_ms": 6.0, "p95_ms": 7.5},
            memory={"parameter_bytes": 2000, "state_bytes": 1200},
            activity={
                "total_spikes": 120.0,
                "spikes_per_neuron": 24.0,
                "firing_rate": 0.12,
                "spike_density": 0.12,
                "per_timestep": [1, 2, 3, 4],
            },
            energy={"total_mj": 0.01},
        )
        models["SNN"] = snn
    return BenchmarkResults(experiment="viz", dataset="toy", seed=0, models=models)


@pytest.mark.parametrize(
    "plotter",
    [plot_accuracy, plot_latency, plot_memory, plot_energy],
)
def test_plots_write_png(plotter, tmp_path: Path):
    path = tmp_path / f"{plotter.__name__}.png"
    handle = plotter(_results(), path)
    assert path.exists() and path.stat().st_size > 0
    handle.close()


def test_spike_plot_requires_spiking_model(tmp_path: Path):
    with pytest.raises(VisualizationError):
        plot_spike_activity(_results(with_snn=False), tmp_path / "spikes.png")


def test_temporal_activity_plot_writes_png(tmp_path: Path):
    path = tmp_path / "temporal.png"
    plot_temporal_activity(_results(), path).close()
    assert path.exists()


def test_pareto_frontier_identification():
    points = pareto_points(_results())
    frontier = {point.name for point in points if point.on_frontier}
    assert frontier == {"ANN", "SNN"}
    table = pareto_table(_results())
    assert {row["model"] for row in table} == {"ANN", "SNN"}


def test_pareto_plot_writes_png(tmp_path: Path):
    path = tmp_path / "pareto.png"
    fig, saved = plot_accuracy_latency(_results(), path)
    assert saved == path and path.exists()
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_pareto_energy_plot(tmp_path: Path):
    path = tmp_path / "pareto_energy.png"
    fig, saved = plot_accuracy_energy(_results(), path)
    assert path.exists()
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_pareto_plot_without_measurements_raises(tmp_path: Path):
    empty = BenchmarkResults(
        experiment="empty", dataset="toy", seed=0, models={"A": ModelResult(name="A", kind="ann")}
    )
    with pytest.raises(VisualizationError):
        plot_pareto(empty, tmp_path / "none.png")


def test_plot_all_skips_unavailable_figures(tmp_path: Path):
    produced = plot_all(_results(with_snn=False), tmp_path)
    assert "accuracy" in produced
    assert "spike_activity" not in produced
    for path in produced.values():
        assert path.exists()
