"""Benchmark orchestration: configuration, dataset normalisation, runner and
the pluggable implementation registries."""

from __future__ import annotations

from neurobench._core.benchmark.configuration import (
    DEFAULT_METRICS,
    BenchmarkConfig,
    TimingConfig,
)
from neurobench._core.benchmark.dataset import Batch, EvaluationData, normalise_batch
from neurobench._core.benchmark.registry import (
    Registry,
    adapter_registry,
    energy_profile_registry,
    metric_registry,
)
from neurobench._core.benchmark.runner import BenchmarkRunner

__all__ = [
    "BenchmarkConfig",
    "BenchmarkRunner",
    "Batch",
    "DEFAULT_METRICS",
    "EvaluationData",
    "Registry",
    "TimingConfig",
    "adapter_registry",
    "energy_profile_registry",
    "metric_registry",
    "normalise_batch",
]
