"""Unit tests for the latency measurement procedure."""

from __future__ import annotations

import numpy as np
import pytest

from neurobench._core.exceptions import MetricError
from neurobench._core.metrics.latency import measure_latency, summarise_latencies


def test_warmup_calls_are_not_measured():
    calls = {"count": 0}

    def work() -> None:
        calls["count"] += 1

    measurement = measure_latency(
        work, batch_size=4, warmup_iterations=5, repetitions=7, device="cpu", sync_cuda=False
    )
    assert calls["count"] == 12
    assert measurement.repetitions == 7
    assert len(measurement.samples_ms) == 7


def test_statistics_are_internally_consistent():
    measurement = measure_latency(
        lambda: sum(range(2000)),
        batch_size=8,
        warmup_iterations=1,
        repetitions=9,
        device="cpu",
        sync_cuda=False,
    )
    samples = np.asarray(measurement.samples_ms)
    assert measurement.mean_ms == pytest.approx(samples.mean())
    assert measurement.median_ms == pytest.approx(np.median(samples))
    assert measurement.min_ms <= measurement.median_ms <= measurement.max_ms
    assert measurement.p95_ms <= measurement.max_ms
    if len(samples) > 1:
        assert measurement.std_ms == pytest.approx(samples.std(ddof=1))


def test_throughput_matches_batch_and_mean():
    measurement = measure_latency(
        lambda: None, batch_size=16, warmup_iterations=0, repetitions=5, device="cpu"
    )
    assert measurement.throughput_samples_per_s == pytest.approx(
        16 * 1000.0 / measurement.mean_ms
    )


def test_measurement_records_batch_size_and_device():
    measurement = measure_latency(lambda: None, batch_size=3, repetitions=2, device="cpu")
    data = measurement.as_dict()
    assert data["batch_size"] == 3
    assert data["device"] == "cpu"
    assert data["repetitions"] == 2
    assert "samples_ms" in data


def test_invalid_repetitions_raise():
    with pytest.raises(MetricError):
        measure_latency(lambda: None, batch_size=1, repetitions=0)


def test_invalid_batch_size_raises():
    with pytest.raises(MetricError):
        measure_latency(lambda: None, batch_size=0, repetitions=1)


def test_summarise_latencies_reports_percentile():
    summary = summarise_latencies([1.0, 2.0, 3.0, 4.0], batch_size=2)
    assert summary["mean_ms"] == pytest.approx(2.5)
    assert summary["median_ms"] == pytest.approx(2.5)
    assert summary["throughput_samples_per_s"] == pytest.approx(2 * 1000 / 2.5)


def test_summarise_empty_raises():
    with pytest.raises(MetricError):
        summarise_latencies([], batch_size=1)
