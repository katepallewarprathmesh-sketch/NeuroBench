"""Public API for NeuroBench.

The :class:`Benchmark` object is the single entry point users need: it owns the
configuration, the registered model adapters and the execution engine, and it
returns a :class:`~neurobench._core.results.aggregation.BenchmarkResults`
container that can be compared, exported and plotted.

Example
-------
>>> from neurobench import Benchmark
>>> benchmark = Benchmark(dataset=test_dataset, models={"ANN": ann, "SNN": snn})
>>> results = benchmark.run()
>>> results.compare()
>>> results.export("results.json")
"""

from __future__ import annotations

from neurobench._core.adapters.base import ModelAdapter
from neurobench._core.benchmark.configuration import BenchmarkConfig, ConfigError
from neurobench._core.benchmark.registry import (
    Registry,
    adapter_registry,
    energy_profile_registry,
    metric_registry,
)
from neurobench._core.benchmark.runner import BenchmarkRunner
from neurobench._core.exceptions import (
    AdapterError,
    BenchmarkExecutionError,
    ConfigurationError,
    EnergyEstimationError,
    MetricError,
    NeuroBenchError,
    SerializationError,
    VisualizationError,
)
from neurobench._core.results.aggregation import BenchmarkResults, ModelResult

__version__ = "0.1.0"

__all__ = [
    "Benchmark",
    "BenchmarkConfig",
    "BenchmarkResults",
    "BenchmarkRunner",
    "ConfigError",
    "ModelAdapter",
    "ModelResult",
    "Registry",
    "adapter_registry",
    "energy_profile_registry",
    "metric_registry",
    "auto_adapter",
    "plot_all",
    "wrap",
    "wrap_model",
    "Adapters",
    "Metrics",
    "Estimator",
    "Visualisation",
    "NeuroBenchError",
    "ConfigurationError",
    "AdapterError",
    "MetricError",
    "EnergyEstimationError",
    "SerializationError",
    "VisualizationError",
    "BenchmarkExecutionError",
    "__version__",
]


# Convenience namespaces: ``neurobench.Metrics.accuracy(...)`` etc. Imported
# after ``__all__`` purely for readability; the subpackages guard their optional
# dependencies internally.
from neurobench._core import adapters as Adapters  # noqa: E402
from neurobench._core import energy as Estimator  # noqa: E402
from neurobench._core import metrics as Metrics  # noqa: E402
from neurobench._core import visualization as Visualisation  # noqa: E402
from neurobench._core.visualization.plots import plot_all  # noqa: E402
from neurobench._core.adapters.factory import auto_adapter, wrap  # noqa: E402

#: Alias kept so ``neurobench.api.wrap(model)`` works like ``neurobench.adapters.wrap``.
wrap_model = auto_adapter


class Benchmark:
    """Coordinate a reproducible ANN/SNN comparison experiment.

    Parameters
    ----------
    dataset:
        Evaluation data. Either a ``(inputs, targets)`` pair, a list of
        batches, or any object exposing ``__len__`` and ``__getitem__``.
    models:
        Mapping of display name to a model adapter, a plain ``torch.nn.Module``,
        or any callable returning logits. Raw objects are wrapped automatically
        by :func:`wrap`, which detects spiking models from their attributes.
    config:
        Optional :class:`BenchmarkConfig`; defaults to
        :meth:`BenchmarkConfig.from_defaults`.
    """

    def __init__(self, dataset, models, config: BenchmarkConfig | None = None):
        self.config = config or BenchmarkConfig.from_defaults()
        self.dataset = dataset
        self.models = {name: auto_adapter(model, name=name) for name, model in models.items()}
        self._results: BenchmarkResults | None = None
        self._runner: BenchmarkRunner | None = None

    # ------------------------------------------------------------------ run
    def run(self) -> BenchmarkResults:
        """Execute the benchmark and return the aggregated results."""
        self._runner = BenchmarkRunner(self.config, dataset=self.dataset)
        for name, adapter in self.models.items():
            self._runner.add_model(name, adapter)
        self._results = self._runner.run()
        return self._results

    @property
    def results(self) -> BenchmarkResults:
        """Return the most recent results, raising if the benchmark has not run."""
        if self._results is None:
            raise ConfigurationError(
                "No results available yet. Call Benchmark.run() before accessing results."
            )
        return self._results

    # -------------------------------------------------------------- helpers
    def run_and_compare(self, **kwargs) -> str:
        """Run the benchmark and immediately return the textual comparison."""
        return self.run().compare(**kwargs)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        names = ", ".join(sorted(self.models))
        return f"Benchmark(models=[{names}], config={self.config!r})"
