"""Unit tests for result aggregation, export and Pareto analysis."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from neurobench import Benchmark
from neurobench._core.exceptions import ConfigurationError, SerializationError
from neurobench._core.results.aggregation import BenchmarkResults, ModelResult


def _make_results() -> BenchmarkResults:
    fast = ModelResult(
        name="Fast",
        kind="ann",
        classification={"accuracy": 0.80},
        latency={"mean_ms": 1.0, "p95_ms": 1.5},
        memory={"total_bytes": 1000, "parameter_bytes": 1000, "state_bytes": 0},
    )
    slow = ModelResult(
        name="Slow",
        kind="snn",
        classification={"accuracy": 0.90},
        latency={"mean_ms": 5.0, "p95_ms": 6.0},
        memory={"total_bytes": 500, "parameter_bytes": 400, "state_bytes": 100},
        activity={"total_spikes": 40.0, "firing_rate": 0.1, "spike_density": 0.1},
        energy={"total_mj": 0.01},
    )
    dominated = ModelResult(
        name="Dominated",
        kind="ann",
        classification={"accuracy": 0.70},
        latency={"mean_ms": 8.0, "p95_ms": 9.0},
        memory={"total_bytes": 2000},
    )
    return BenchmarkResults(
        experiment="unit",
        dataset="toy",
        seed=42,
        models={m.name: m for m in (fast, slow, dominated)},
    )


def test_summary_uses_schema_keys():
    model = _make_results()["Slow"]
    summary = model.summary()
    for key in ("accuracy", "latency_ms", "memory_bytes", "spike_count"):
        assert key in summary
    assert summary["accuracy"] == 0.90
    assert summary["spike_count"] == 40.0


def test_missing_measurements_become_none():
    model = ModelResult(name="Empty", kind="ann")
    assert model.accuracy is None
    assert model.latency_ms is None
    assert model.memory_bytes is None
    assert model.estimated_energy_mj is None


def test_compare_table_lists_every_model():
    table = _make_results().compare()
    lines = [line for line in table.splitlines() if line.strip()]
    assert lines[0].startswith("model")
    assert len(lines) == 2 + 3  # header + separator + three models


def test_compare_rejects_unknown_metric():
    with pytest.raises(ConfigurationError):
        _make_results().compare(metrics=("accuracy", "vibes"))


def test_compare_handles_missing_values():
    table = _make_results().compare(metrics=("accuracy", "estimated_energy_mj"))
    assert "n/a" in table


def test_rankings_skip_missing_values():
    results = _make_results()
    ranked = results.rankings("accuracy")
    assert [name for name, _ in ranked] == ["Slow", "Fast", "Dominated"]
    assert results.best("latency_ms", descending=False) == "Fast"


def test_json_export_round_trip(tmp_path: Path):
    results = _make_results()
    path = results.export(tmp_path / "nested" / "results.json")
    assert path.exists()

    payload = json.loads(path.read_text())
    assert payload["experiment"] == "unit"
    assert payload["models"]["Slow"]["summary"]["accuracy"] == 0.90
    assert payload["summaries"]["Fast"]["latency_ms"] == 1.0

    restored = BenchmarkResults.load(path)
    assert restored.model_names() == results.model_names()
    assert restored["Slow"].accuracy == 0.90
    assert restored["Slow"].activity["total_spikes"] == 40.0


def test_csv_export_has_one_row_per_model(tmp_path: Path):
    results = _make_results()
    path = results.export(tmp_path / "results.csv")
    rows = list(csv.DictReader(io.StringIO(path.read_text())))
    assert len(rows) == 3
    assert {row["model"] for row in rows} == {"Fast", "Slow", "Dominated"}
    assert rows[0]["accuracy"] != ""


def test_unsupported_format_raises(tmp_path: Path):
    with pytest.raises(SerializationError):
        _make_results().export(tmp_path / "results.yaml")


def test_load_missing_file_raises(tmp_path: Path):
    with pytest.raises(SerializationError):
        BenchmarkResults.load(tmp_path / "missing.json")


def test_load_invalid_json_raises(tmp_path: Path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(SerializationError):
        BenchmarkResults.load(bad)


def test_getitem_unknown_model_raises():
    with pytest.raises(ConfigurationError):
        _make_results()["Ghost"]


def test_pareto_front_accuracy_vs_latency():
    results = _make_results()
    frontier = results.pareto_front(x="latency_ms", y="accuracy")
    assert set(frontier) == {"Fast", "Slow"}
    assert "Dominated" not in frontier


def test_pareto_requires_both_measurements():
    results = _make_results()
    results.models["Incomplete"] = ModelResult(name="Incomplete", kind="ann")
    frontier = results.pareto_front(x="latency_ms", y="accuracy")
    assert "Incomplete" not in frontier


def test_to_table_is_flat():
    rows = _make_results().to_table(metrics=("accuracy", "latency_ms"))
    assert rows[0] == {"model": "Fast", "accuracy": 0.80, "latency_ms": 1.0}


def test_real_benchmark_export_round_trip(tmp_path: Path, ann_model, snn_model, toy_batches):
    from neurobench import BenchmarkConfig
    from neurobench._core.benchmark.configuration import TimingConfig

    config = BenchmarkConfig(seed=1, timing=TimingConfig(warmup_iterations=0, repetitions=2))
    benchmark = Benchmark(
        dataset=toy_batches, models={"ANN": ann_model, "SNN": snn_model}, config=config
    )
    results = benchmark.run()
    path = results.export(tmp_path / "real.json")
    restored = BenchmarkResults.load(path)
    assert restored["SNN"].spike_count == pytest.approx(results["SNN"].spike_count)
    assert restored.metadata["seed"] == 1
