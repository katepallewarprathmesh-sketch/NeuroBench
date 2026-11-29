"""Inference latency and throughput measurement.

Timing boundaries are explicit: the benchmark engine hands this module a
zero-argument callable that executes exactly one forward pass (excluding input
preparation unless requested otherwise). Warm-up iterations run untimed so that
allocator and kernel autotuning effects do not contaminate the distribution.
"""

from __future__ import annotations

import dataclasses
import statistics
import time
from typing import Any, Callable

import numpy as np

from neurobench._core.exceptions import MetricError


@dataclasses.dataclass
class LatencyMeasurement:
    """Summary of a repeated latency measurement in milliseconds."""

    mean_ms: float
    median_ms: float
    std_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float
    throughput_samples_per_s: float
    batch_size: int
    repetitions: int
    warmup_iterations: int
    device: str
    samples_ms: list[float] = dataclasses.field(default_factory=list)
    preprocessing_mean_ms: float | None = None

    def as_dict(self, include_samples: bool = True) -> dict[str, Any]:
        data = {
            "mean_ms": self.mean_ms,
            "median_ms": self.median_ms,
            "std_ms": self.std_ms,
            "p95_ms": self.p95_ms,
            "min_ms": self.min_ms,
            "max_ms": self.max_ms,
            "throughput_samples_per_s": self.throughput_samples_per_s,
            "batch_size": self.batch_size,
            "repetitions": self.repetitions,
            "warmup_iterations": self.warmup_iterations,
            "device": self.device,
        }
        if include_samples:
            data["samples_ms"] = list(self.samples_ms)
        if self.preprocessing_mean_ms is not None:
            data["preprocessing_mean_ms"] = self.preprocessing_mean_ms
        return data


def _synchronize(device: str | None, enabled: bool) -> None:
    """Block until queued CUDA work completes when timing on GPU."""
    if not enabled or not device or "cuda" not in str(device):
        return
    try:
        import torch

        if torch.cuda.is_available():  # pragma: no cover - requires GPU
            torch.cuda.synchronize()
    except Exception:  # pragma: no cover - torch missing
        return


def measure_latency(
    callable_fn: Callable[[], Any],
    *,
    batch_size: int,
    warmup_iterations: int = 3,
    repetitions: int = 20,
    device: str = "cpu",
    sync_cuda: bool = True,
    preprocessing_samples_ms: list[float] | None = None,
) -> LatencyMeasurement:
    """Time ``callable_fn`` repeatedly and summarise the distribution.

    Parameters
    ----------
    callable_fn:
        Zero-argument function executing exactly one inference pass.
    batch_size:
        Samples processed per call, used to derive throughput.
    warmup_iterations:
        Untimed executions executed first.
    repetitions:
        Timed executions.
    device:
        Device label recorded in the measurement.
    sync_cuda:
        Synchronise CUDA before/after each timed region.
    preprocessing_samples_ms:
        Optional independently timed input preparation samples, reported as
        ``preprocessing_mean_ms`` so preprocessing cost stays separable from
        model execution cost.
    """
    if repetitions < 1:
        raise MetricError("repetitions must be >= 1")
    if batch_size < 1:
        raise MetricError("batch_size must be >= 1")

    for _ in range(max(0, warmup_iterations)):
        callable_fn()

    samples: list[float] = []
    for _ in range(repetitions):
        _synchronize(device, sync_cuda)
        start = time.perf_counter()
        callable_fn()
        _synchronize(device, sync_cuda)
        samples.append((time.perf_counter() - start) * 1_000.0)

    array = np.asarray(samples, dtype=np.float64)
    mean_ms = float(array.mean())
    throughput = (batch_size * 1_000.0 / mean_ms) if mean_ms > 0 else float("inf")
    return LatencyMeasurement(
        mean_ms=mean_ms,
        median_ms=float(np.median(array)),
        std_ms=float(array.std(ddof=1)) if array.size > 1 else 0.0,
        p95_ms=float(np.percentile(array, 95)),
        min_ms=float(array.min()),
        max_ms=float(array.max()),
        throughput_samples_per_s=throughput,
        batch_size=int(batch_size),
        repetitions=int(repetitions),
        warmup_iterations=int(warmup_iterations),
        device=str(device),
        samples_ms=samples,
        preprocessing_mean_ms=(
            float(np.mean(preprocessing_samples_ms)) if preprocessing_samples_ms else None
        ),
    )


def summarise_latencies(values_ms: list[float], batch_size: int) -> dict[str, float]:
    """Summarise already-collected latency samples (used for preprocessing time)."""
    if not values_ms:
        raise MetricError("no latency samples to summarise")
    array = np.asarray(values_ms, dtype=np.float64)
    mean = float(array.mean())
    return {
        "mean_ms": mean,
        "median_ms": float(statistics.median(values_ms)),
        "std_ms": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "p95_ms": float(np.percentile(array, 95)),
        "throughput_samples_per_s": (batch_size * 1_000.0 / mean) if mean > 0 else float("inf"),
    }


__all__ = ["LatencyMeasurement", "measure_latency", "summarise_latencies"]
