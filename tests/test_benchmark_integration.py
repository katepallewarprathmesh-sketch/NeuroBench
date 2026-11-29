"""Integration tests: full benchmark runs for ANN, SNN and mixed comparisons."""

from __future__ import annotations

import numpy as np
import pytest

from neurobench import Benchmark, BenchmarkConfig
from neurobench._core.benchmark.configuration import TimingConfig
from neurobench._core.benchmark.runner import BenchmarkRunner
from neurobench._core.exceptions import BenchmarkExecutionError, ConfigurationError
from neurobench._core.results.aggregation import BenchmarkResults


def test_ann_benchmark_produces_complete_results(ann_model, toy_batches, fast_config):
    benchmark = Benchmark(dataset=toy_batches, models={"ANN": ann_model}, config=fast_config)
    results = benchmark.run()

    assert isinstance(results, BenchmarkResults)
    model = results["ANN"]
    assert model.kind == "ann"
    assert 0.0 <= model.accuracy <= 1.0
    assert model.latency_ms is not None and model.latency_ms >= 0
    assert model.memory_bytes and model.memory_bytes > 0
    assert model.classification["samples"] == 320
    assert model.activity is None
    assert len(model.classification["confusion_matrix"]) == 5
    assert not model.errors


def test_snn_benchmark_records_spike_activity(snn_model, toy_batches, fast_config):
    benchmark = Benchmark(dataset=toy_batches, models={"SNN": snn_model}, config=fast_config)
    results = benchmark.run()

    model = results["SNN"]
    assert model.kind == "snn"
    assert model.spike_count is not None and model.spike_count > 0
    assert model.activity["neurons"] == 5
    assert model.activity["timesteps"] == 8
    assert model.activity["neuron_updates"] == 8 * 320 * 5
    assert model.estimated_energy_mj is not None
    assert not model.errors


def test_multi_model_comparison_covers_both_kinds(ann_model, snn_model, toy_batches, fast_config):
    benchmark = Benchmark(
        dataset=toy_batches, models={"ANN": ann_model, "SNN": snn_model}, config=fast_config
    )
    results = benchmark.run()

    assert set(results.model_names()) == {"ANN", "SNN"}
    table = results.compare()
    assert "ANN" in table and "SNN" in table
    assert results.best("accuracy") in {"ANN", "SNN"}
    assert len(results.rankings("latency_ms", descending=False)) == 2


def test_results_are_reproducible_for_fixed_seed(ann_model, toy_batches, fast_config):
    first = Benchmark(dataset=toy_batches, models={"ANN": ann_model}, config=fast_config).run()
    second = Benchmark(dataset=toy_batches, models={"ANN": ann_model}, config=fast_config).run()

    assert first["ANN"].accuracy == second["ANN"].accuracy
    assert np.allclose(
        first["ANN"].classification["confusion_matrix"],
        second["ANN"].classification["confusion_matrix"],
    )
    assert first.metadata["seed"] == second.metadata["seed"] == fast_config.seed


def test_configuration_metadata_is_recorded(ann_model, toy_batches, fast_config):
    results = Benchmark(dataset=toy_batches, models={"ANN": ann_model}, config=fast_config).run()
    metadata = results.metadata
    for key in (
        "dataset_name",
        "dataset_version",
        "dataset_split",
        "num_samples",
        "seed",
        "device",
        "precision",
        "timing",
        "numpy",
        "python",
    ):
        assert key in metadata, key
    assert metadata["num_batches"] == 10
    assert results.config["experiment"] == "test_experiment"


def test_runner_rejects_missing_dataset(ann_model):
    runner = BenchmarkRunner(BenchmarkConfig.from_defaults())
    runner.add_model("ANN", __import__("neurobench")._core.adapters.ann.ANNAdapter(ann_model))
    with pytest.raises(BenchmarkExecutionError):
        runner.run()


def test_runner_rejects_duplicate_model_name(ann_model, toy_batches, fast_config):
    from neurobench._core.adapters.ann import ANNAdapter

    runner = BenchmarkRunner(fast_config, dataset=toy_batches)
    runner.add_model("ANN", ANNAdapter(ann_model))
    with pytest.raises(ConfigurationError):
        runner.add_model("ANN", ANNAdapter(ann_model))


def test_broken_model_is_isolated(ann_model, toy_batches, fast_config):
    def broken(inputs):
        raise RuntimeError("boom")

    benchmark = Benchmark(
        dataset=toy_batches, models={"ANN": ann_model, "Broken": broken}, config=fast_config
    )
    results = benchmark.run()

    assert results["ANN"].errors == []
    assert results["Broken"].errors, "broken model must report its failure"
    assert any("metrics" in message for message in results["Broken"].errors)
    assert results.metadata["model_errors"].keys() == {"Broken"}


def test_disabled_metrics_are_not_computed(ann_model, toy_batches):
    config = BenchmarkConfig(
        experiment="accuracy_only",
        metrics=("accuracy", "latency"),
        timing=TimingConfig(warmup_iterations=0, repetitions=2),
    ).validate()
    results = Benchmark(dataset=toy_batches, models={"ANN": ann_model}, config=config).run()
    model = results["ANN"]
    assert "accuracy" in model.classification
    assert "precision" not in model.classification
    assert model.latency
    assert not model.memory
    assert model.energy is None


def test_batch_size_override_rebatches_the_dataset(ann_model, toy_tensors):
    inputs, targets = toy_tensors
    config = BenchmarkConfig(
        experiment="rebatch",
        batch_size=50,
        timing=TimingConfig(warmup_iterations=0, repetitions=2),
    ).validate()
    results = Benchmark(dataset=(inputs, targets), models={"ANN": ann_model}, config=config).run()
    assert results.metadata["num_batches"] == 7  # ceil(320 / 50)
    assert results.metadata["batch_size"] == 50


def test_results_property_raises_before_run(ann_model, toy_batches):
    benchmark = Benchmark(dataset=toy_batches, models={"ANN": ann_model})
    with pytest.raises(ConfigurationError):
        _ = benchmark.results


def test_run_and_compare_returns_text(ann_model, toy_batches, fast_config):
    text = Benchmark(dataset=toy_batches, models={"ANN": ann_model}, config=fast_config).run_and_compare()
    assert "accuracy" in text and "ANN" in text


def test_callable_models_are_supported(toy_batches, fast_config):
    rng = np.random.default_rng(0)
    weights = rng.normal(size=(32, 5)).astype(np.float32)

    def dense(inputs):
        return np.asarray(inputs, dtype=np.float32) @ weights

    results = Benchmark(dataset=toy_batches, models={"NumPy": dense}, config=fast_config).run()
    assert results["NumPy"].accuracy is not None
    assert results["NumPy"].memory_bytes == 0
    assert results["NumPy"].estimated_energy_mj is not None


def test_dictionary_batches_and_mapping_dataset(ann_model, toy_tensors, fast_config):
    inputs, targets = toy_tensors
    dataset = {"inputs": inputs, "targets": targets}
    results = Benchmark(dataset=dataset, models={"ANN": ann_model}, config=fast_config).run()
    assert results.metadata["num_samples"] == 320


def test_single_model_statistics_are_consistent(ann_model, toy_batches, fast_config):
    results = Benchmark(dataset=toy_batches, models={"ANN": ann_model}, config=fast_config).run()
    latency = results["ANN"].latency
    assert latency["min_ms"] <= latency["median_ms"] <= latency["max_ms"]
    assert latency["p95_ms"] <= latency["max_ms"] + 1e-9
    assert latency["batch_size"] == 32
    assert latency["repetitions"] == fast_config.timing.repetitions
