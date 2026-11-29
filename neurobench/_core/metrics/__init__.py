"""Metric namespace.

Submodules group metrics by what they measure:

* :mod:`classification` — accuracy, precision/recall/F1, confusion matrix,
* :mod:`latency` — inference timing and throughput,
* :mod:`memory` — parameter, state and peak memory accounting,
* :mod:`activity` — spike counts, rates, densities and synaptic operations.
"""

from __future__ import annotations

from neurobench._core.metrics.activity import (
    ActivityMetrics,
    compute_activity_metrics,
    firing_rate,
    spike_density,
    total_spikes,
)
from neurobench._core.metrics.classification import (
    accuracy,
    compute_classification_metrics,
    confusion_matrix,
    precision_recall_f1,
)
from neurobench._core.metrics.latency import LatencyMeasurement, measure_latency
from neurobench._core.metrics.memory import MemoryMeasurement, measure_memory

__all__ = [
    "ActivityMetrics",
    "LatencyMeasurement",
    "MemoryMeasurement",
    "accuracy",
    "compute_activity_metrics",
    "compute_classification_metrics",
    "confusion_matrix",
    "firing_rate",
    "measure_latency",
    "measure_memory",
    "precision_recall_f1",
    "spike_density",
    "total_spikes",
]
