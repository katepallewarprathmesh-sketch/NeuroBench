"""Extend NeuroBench with a custom model adapter.

Adapters implement five responsibilities (initialise, reset_state,
prepare_inputs, infer, describe). Anything callable can be benchmarked, so a
NumPy model or an externally hosted model server can join the experiment.

Run from the repository root::

    python examples/custom_adapter.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running the examples directly from a source checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from neurobench import Benchmark, BenchmarkConfig
from neurobench._core.adapters.ann import ANNAdapter
from neurobench._core.adapters.base import AdapterMetadata


class CentroidAdapter(ANNAdapter):
    """Adapter for a nearest-centroid classifier defined by a weight matrix.

    The model is a pure NumPy callable, so parameter metadata must be supplied
    explicitly: the adapter cannot discover it from a torch module.
    """

    kind = "ann"

    def describe(self) -> AdapterMetadata:
        weights = self.model.weights
        return AdapterMetadata(
            name=self.name,
            kind=self.kind,
            framework="numpy",
            parameter_count=int(weights.size),
            size_bytes=int(weights.nbytes),
            dtype=str(weights.dtype),
            state_bytes=0,
            extra={"classifier": "nearest-centroid", "checkpoint_hash": "sha256:pending"},
        )


class CentroidModel:
    """Nearest-centroid classifier returning negative squared distances."""

    def __init__(self, centroids: np.ndarray) -> None:
        self.weights = centroids.astype(np.float32)

    def __call__(self, inputs: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(inputs, dtype=np.float32))
        # (batch, 1, features) - (1, classes, features) -> squared distances
        distances = ((x[:, None, :] - self.weights[None, :, :]) ** 2).sum(axis=-1)
        return -distances


def main() -> None:
    rng = np.random.default_rng(0)
    classes, features = 4, 16
    centroids = rng.normal(size=(classes, features)).astype(np.float32)

    inputs = np.repeat(centroids, 30, axis=0) + rng.normal(scale=0.5, size=(120, features))
    targets = np.repeat(np.arange(classes), 30)

    model = CentroidModel(centroids)
    reference = lambda x: np.asarray(x) @ centroids.T.astype(np.float32)  # noqa: E731

    config = BenchmarkConfig(experiment="custom_adapter", dataset_name="synthetic-centroids")
    benchmark = Benchmark(
        dataset=(inputs, targets),
        models={"Centroid": CentroidAdapter(model, name="Centroid"), "Linear": reference},
        config=config,
    )
    results = benchmark.run()
    print(results.compare(metrics=("accuracy", "latency_ms", "memory_bytes")))
    print()
    print("Centroid metadata:", results["Centroid"].metadata)


if __name__ == "__main__":
    main()
