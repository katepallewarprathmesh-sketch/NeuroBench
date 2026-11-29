"""Unit tests for benchmark configuration validation and persistence."""

from __future__ import annotations

from pathlib import Path

import pytest

from neurobench import BenchmarkConfig
from neurobench._core.benchmark.configuration import DEFAULT_METRICS, TimingConfig
from neurobench._core.exceptions import ConfigurationError


def test_defaults_are_valid():
    config = BenchmarkConfig.from_defaults()
    assert config.seed == 42
    assert config.metrics == DEFAULT_METRICS


def test_negative_seed_is_rejected():
    with pytest.raises(ConfigurationError):
        BenchmarkConfig(seed=-1).validate()


def test_zero_batch_size_is_rejected():
    with pytest.raises(ConfigurationError):
        BenchmarkConfig(batch_size=0).validate()


def test_unknown_metric_is_rejected():
    with pytest.raises(ConfigurationError):
        BenchmarkConfig(metrics=("accuracy", "telepathy")).validate()


def test_negative_warmup_is_rejected():
    config = BenchmarkConfig(timing=TimingConfig(warmup_iterations=-1))
    with pytest.raises(ConfigurationError):
        config.validate()


def test_zero_repetitions_is_rejected():
    config = BenchmarkConfig(timing=TimingConfig(repetitions=0))
    with pytest.raises(ConfigurationError):
        config.validate()


def test_with_metrics_restricts_configuration():
    config = BenchmarkConfig.from_defaults().with_metrics("accuracy", "latency")
    assert config.metrics == ("accuracy", "latency")
    assert config.enabled("accuracy")
    assert not config.enabled("energy")


def test_without_metrics_keeps_order():
    config = BenchmarkConfig.from_defaults().without_metrics("energy", "memory")
    assert "energy" not in config.metrics
    assert "memory" not in config.metrics
    assert config.metrics[0] == "accuracy"


def test_round_trip_through_dict():
    original = BenchmarkConfig(
        experiment="roundtrip",
        seed=3,
        batch_size=8,
        timing=TimingConfig(warmup_iterations=2, repetitions=5),
        input_shape=(3, 32, 32),
    )
    restored = BenchmarkConfig.from_dict(original.as_dict())
    assert restored.experiment == "roundtrip"
    assert restored.timing.repetitions == 5
    assert restored.input_shape == (3, 32, 32)


def test_save_and_load(tmp_path: Path):
    config = BenchmarkConfig(experiment="persisted", seed=11).validate()
    path = config.save(tmp_path / "configs" / "bench.json")
    assert path.exists()
    loaded = BenchmarkConfig.load(path)
    assert loaded.experiment == "persisted"
    assert loaded.seed == 11


def test_unsupported_precision_is_rejected():
    with pytest.raises(ConfigurationError):
        BenchmarkConfig(precision="float8").validate()


def test_precision_none_uses_profile_reference():
    assert BenchmarkConfig.from_defaults().precision is None


def test_load_missing_file_raises(tmp_path: Path):
    with pytest.raises(ConfigurationError):
        BenchmarkConfig.load(tmp_path / "missing.json")
