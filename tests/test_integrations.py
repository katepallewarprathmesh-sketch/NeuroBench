"""Tests for the sibling-project integration layer.

The contract tests use lightweight stand-ins that mimic the *documented* shapes
of NeuroAudio, Sensor2Spike and SpikeForge, so they run in CI without those
packages installed. Tests that need a real package are guarded with
``pytest.importorskip``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from neurobench import Benchmark, BenchmarkConfig
from neurobench._core.benchmark.configuration import TimingConfig
from neurobench._core.results.aggregation import BenchmarkResults, ModelResult
from neurobench.integrations import (
    INTEGRATIONS,
    available,
    export_handoff,
    handoff_document,
    inspect_integration,
    merge_into_neuroaudio_export,
    status,
    to_neuroaudio_payload,
    to_neuroaudio_record,
    to_sensor2spike_metrics,
    to_spikeforge_attachment,
)
from neurobench.integrations._deps import INSTALL_HINTS, IntegrationStatus, try_import_sibling
from neurobench.integrations._bridge import HANDOFF_FORMAT, attach_to_analysis_report

FAST = TimingConfig(warmup_iterations=0, repetitions=3)


# --------------------------------------------------------------------- doubles
class FakeEncoder:
    """Mimics a NeuroAudio / Sensor2Spike rate encoder."""

    name = "rate"
    steps = 6
    num_neurons = 12
    n_channels_ = 3
    n_neurons_ = 3

    def fit(self, features, fs=None):
        self._fitted = True
        return self

    def encode(self, features):
        array = np.asarray(features, dtype=np.float32)
        n = array.shape[0]
        rng = np.random.default_rng(0)
        return (rng.random((n, self.steps, self.num_neurons)) > 0.7).astype(np.uint8)

    def transform(self, window, fs=None):
        array = np.asarray(window, dtype=np.float64)
        steps = 40
        rng = np.random.default_rng(1)
        spikes = (rng.random((steps, array.shape[-1])) > 0.6).astype(np.uint8)

        class _Train:
            pass

        train = _Train()
        train.spikes = spikes
        train.dt = 0.001
        return train


class FakeSNNOutput:
    """Mirrors neuroaudio SNNOutput: spike_counts is the graded readout current."""

    def __init__(self, batch: int, classes: int, timesteps: int) -> None:
        self.logits = torch.randn(batch, classes)
        # graded (can be negative) -- NOT a binary spike raster
        self.spike_counts = torch.randn(timesteps, batch, classes)
        self.membrane = torch.randn(batch, classes)
        self.total_spikes = 1234.0
        self.neuron_updates = timesteps * batch * (classes + 4)
        self.timesteps = timesteps
        self.readout_spikes = 12.5
        self.layer_spikes = [1000.0, 234.0]
        self.input_spikes = 512.0
        self.batch = batch


class FakeNeuroAudioSNN(torch.nn.Module):
    cfg = type("Cfg", (), {"hidden": (8,), "num_classes": 4, "input_dim": 12,
                           "neuron": "lif", "time_slices": 1})()

    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(12, 4)

    def forward(self, spikes, return_output: bool = False):
        batch = spikes.shape[0]
        if return_output:
            return FakeSNNOutput(batch, 4, int(spikes.shape[1]))
        return self.fc(spikes.mean(dim=1))


class FakeSpikeForgeReport:
    status = "compatible"
    resources = {
        "neurons": 20,
        "synapses": 160,
        "stored_weights": 160,
        "weight_parameter_bytes": 640,
        "estimated_memory_bytes": 700,
    }
    issues: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    compatibility = type("Compat", (), {"profile": "generic_neuromorphic"})()

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "profile": self.compatibility.profile,
            "resources": dict(self.resources),
            "issues": list(self.issues),
            "warnings": list(self.warnings),
        }


def _sample_results() -> BenchmarkResults:
    ann = ModelResult(
        name="ANN",
        kind="ann",
        classification={"accuracy": 0.9, "f1": 0.88, "precision": 0.87, "recall": 0.86},
        latency={"mean_ms": 1.5, "p95_ms": 2.0, "throughput_samples_per_s": 500.0,
                 "device": "cpu"},
        memory={"parameter_bytes": 4096, "state_bytes": 0, "total_bytes": 4096},
        metadata={"parameter_count": 1024, "extra": {"encoder": "rate"}},
        energy={"total_mj": 0.002, "profile": "ann_float32"},
    )
    snn = ModelResult(
        name="SNN",
        kind="snn",
        classification={"accuracy": 0.85, "f1": 0.8, "precision": 0.81, "recall": 0.79},
        latency={"mean_ms": 9.0, "p95_ms": 11.0, "throughput_samples_per_s": 70.0,
                 "device": "cpu"},
        memory={"parameter_bytes": 2048, "state_bytes": 512, "total_bytes": 2560},
        activity={"total_spikes": 480.0, "firing_rate": 0.2, "spike_density": 0.2,
                  "synaptic_operations": 3840, "neuron_updates": 600},
        metadata={"parameter_count": 512},
        energy={"total_mj": 0.001, "profile": "lif_cpu_reference"},
    )
    return BenchmarkResults(
        experiment="integration_test",
        dataset="toy",
        seed=7,
        models={"ANN": ann, "SNN": snn},
        metadata={"device": "cpu", "seed": 7},
    )


# ------------------------------------------------------------------- deps layer
def test_status_covers_every_integration():
    report = status()
    assert set(report) == set(INTEGRATIONS)
    assert all(isinstance(item, IntegrationStatus) for item in report.values())


def test_unavailable_integration_reports_install_hint():
    # A package that cannot exist must degrade to unavailable, never raise.
    check = inspect_integration("neuroaudio")
    assert isinstance(check.available, bool)
    if not check.available:
        assert "neuroaudio" in check.install_hint.lower() or "pip" in check.install_hint


def test_every_integration_has_a_hint():
    assert set(INSTALL_HINTS) == set(INTEGRATIONS)
    assert all("pip install" in hint for hint in INSTALL_HINTS.values())


def test_try_import_returns_none_for_missing_package():
    assert try_import_sibling("this_package_does_not_exist_xyz") is None


def test_available_is_a_subset():
    assert set(available()) <= set(INTEGRATIONS)


def test_require_unknown_integration_raises_value_error():
    from neurobench.integrations import require

    with pytest.raises(ValueError):
        require("not-an-integration")


# -------------------------------------------------------------------- bridge
def test_neuroaudio_record_uses_documented_keys():
    record = to_neuroaudio_record(_sample_results()["SNN"])
    for key in (
        "accuracy",
        "macro_f1",
        "macro_precision",
        "macro_recall",
        "model_parameters",
        "model_footprint_mb",
        "inference_latency_ms",
        "synaptic_operations",
        "total_spikes",
        "firing_rate",
        "neuron_updates",
    ):
        assert key in record, key
    assert record["accuracy"] == 0.85
    assert record["inference_latency_ms"] == 9.0
    assert record["total_spikes"] == 480.0
    assert record["measured"]["energy"] == 0.001


def test_neuroaudio_payload_shape():
    payload = to_neuroaudio_payload(_sample_results())
    assert payload["format"] == "neurobench-compatible"
    assert payload["version"] == 1
    assert set(payload["results"]) == {"ANN", "SNN"}


def test_sensor2spike_metrics_drop_missing_values():
    metrics = to_sensor2spike_metrics(_sample_results()["ANN"])
    assert metrics["accuracy"] == 0.9
    assert "total_spikes" not in metrics  # ANN has no activity block
    assert all(value is not None for value in metrics.values())


def test_spikeforge_attachment_contains_measurements():
    block = to_spikeforge_attachment(_sample_results()["SNN"])
    assert block["kind"] == "snn"
    assert block["measurements"]["latency_ms"] == 9.0
    assert block["measurements"]["total_spikes"] == 480.0


def test_attach_to_analysis_report_merges():
    merged = attach_to_analysis_report(FakeSpikeForgeReport(), _sample_results()["ANN"])
    assert merged["status"] == "compatible"
    assert merged["neurobench"]["measurements"]["accuracy"] == 0.9


def test_handoff_document_has_all_sections():
    doc = handoff_document(_sample_results())
    assert doc["format"] == HANDOFF_FORMAT
    assert set(doc["models"]) == {"neuroaudio", "sensor2spike", "spikeforge"}
    assert doc["experiment"]["seed"] == 7
    json.dumps(doc)  # must be JSON serialisable


def test_export_handoff_writes_json(tmp_path: Path):
    path = export_handoff(_sample_results(), tmp_path / "nested" / "run.handoff.json")
    assert path.exists()
    assert json.loads(path.read_text())["format"] == HANDOFF_FORMAT


def test_merge_into_neuroaudio_export_never_overwrites():
    existing = {"format": "neurobench-compatible", "results": {"SNN": {"accuracy": 0.99}}}
    merged = merge_into_neuroaudio_export(existing, _sample_results())
    assert merged["results"]["SNN"]["accuracy"] == 0.99  # preserved
    assert "ANN" in merged["results"]  # added
    assert merged["neurobench"]["seed"] == 7


# ------------------------------------------------- NeuroAudio adapter (double)
def test_neuroaudio_adapter_requires_encoder():
    from neurobench.integrations.neuroaudio import NeuroAudioSNNAdapter

    with pytest.raises(Exception):
        NeuroAudioSNNAdapter(FakeNeuroAudioSNN())


def test_neuroaudio_adapter_encodes_and_records_all_layer_spikes():
    from neurobench.integrations.neuroaudio import NeuroAudioSNNAdapter

    adapter = NeuroAudioSNNAdapter(FakeNeuroAudioSNN(), FakeEncoder(), name="SNN")
    output = adapter.infer(np.random.randn(5, 3, 20))
    assert output.logits.shape == (5, 4)
    assert output.timesteps == 6
    # authoritative all-layer counts, not raster sums
    assert output.extra["total_spikes"] == 1234.0
    assert output.extra["neuron_updates"] == 6 * 5 * 8
    assert output.extra["layer_spikes"] == [1000.0, 234.0]
    # graded readout is NOT exposed as spikes by default
    assert output.spikes is None


def test_neuroaudio_adapter_optional_raster_is_binary():
    from neurobench.integrations.neuroaudio import NeuroAudioSNNAdapter

    adapter = NeuroAudioSNNAdapter(
        FakeNeuroAudioSNN(), FakeEncoder(), include_membrane_raster=True
    )
    output = adapter.infer(np.random.randn(4, 3, 20))
    assert output.spikes is not None
    assert np.isin(output.spikes, [0.0, 1.0]).all()


def test_neuroaudio_benchmark_end_to_end():
    from neurobench.integrations.neuroaudio import build_neuroaudio_benchmark

    rng = np.random.default_rng(0)
    features = rng.normal(size=(24, 3, 20)).astype(np.float32)
    labels = rng.integers(0, 4, 24)
    ann = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(60, 4))
    snn = FakeNeuroAudioSNN()
    from neurobench.integrations.neuroaudio import NeuroAudioSNNAdapter

    benchmark = build_neuroaudio_benchmark(
        ann=ann,
        features=features,
        labels=labels,
        extra_models={"SNN": NeuroAudioSNNAdapter(snn, FakeEncoder())},
        repetitions=3,
    )
    results = benchmark.run()
    assert not results["ANN"].errors
    assert not results["SNN"].errors
    assert results["SNN"].accuracy is not None


def test_neuroaudio_geometry_mismatch_fails_at_construction():
    """A width/time_slices mismatch must not surface as a mid-run failure."""
    from neurobench.integrations.neuroaudio import NeuroAudioSNNAdapter

    model = FakeNeuroAudioSNN()  # cfg: input_dim=12, time_slices=1
    encoder = FakeEncoder()  # num_neurons=12 -> consistent
    NeuroAudioSNNAdapter(model, encoder)  # no raise

    model.cfg = type("Cfg", (), {"num_classes": 4, "time_slices": 5, "input_dim": 3})()
    with pytest.raises(Exception) as info:
        NeuroAudioSNNAdapter(model, encoder)
    assert "num_neurons" in str(info.value) or "input_dim" in str(info.value)


def test_neuroaudio_requires_a_model():
    from neurobench.integrations.neuroaudio import build_neuroaudio_benchmark

    with pytest.raises(Exception):
        build_neuroaudio_benchmark(features=np.zeros((4, 3, 8)), labels=[0, 1, 0, 1])


# ------------------------------------------------ sensor2spike adapters (double)
def test_sensor2spike_encoder_adapter_reports_activity():
    from neurobench.integrations.sensor2spike import Sensor2SpikeEncoderAdapter

    adapter = Sensor2SpikeEncoderAdapter(FakeEncoder(), name="rate")
    windows = np.random.randn(4, 30, 3)
    output = adapter.infer(windows)
    assert output.spikes.shape[1] == 4
    assert output.spikes.shape[2] == 3
    assert output.extra["total_spikes"] == float(output.spikes.sum())
    assert output.timesteps == 40


def test_sensor2spike_encoder_adapter_benchmark():
    from neurobench.integrations.sensor2spike import Sensor2SpikeEncoderAdapter

    rng = np.random.default_rng(0)
    windows = rng.normal(size=(12, 30, 3))
    labels = rng.integers(0, 3, 12)
    benchmark = Benchmark(
        dataset=(torch.as_tensor(windows, dtype=torch.float32), torch.as_tensor(labels)),
        models={
            "rate": Sensor2SpikeEncoderAdapter(FakeEncoder(), name="rate"),
            "threshold": Sensor2SpikeEncoderAdapter(FakeEncoder(), name="threshold"),
        },
        config=BenchmarkConfig(experiment="s2s_double", timing=FAST),
    )
    results = benchmark.run()
    assert results["rate"].spike_count and results["rate"].spike_count > 0
    assert results["rate"].estimated_energy_mj is not None
    assert not results["rate"].errors


# ------------------------------------------------------ runner + handoff config
def test_configuration_exposes_handoff_flags():
    config = BenchmarkConfig.from_defaults()
    assert config.integration_handoff is False
    assert set(config.integrations) == set(INTEGRATIONS)


def test_export_writes_handoff_when_enabled(tmp_path: Path):
    model = torch.nn.Linear(6, 3)
    config = BenchmarkConfig(experiment="handoff", integration_handoff=True, timing=FAST)
    results = Benchmark(
        dataset=(torch.randn(12, 6), torch.randint(0, 3, (12,))),
        models={"m": model},
        config=config,
    ).run()
    json_path = results.export(tmp_path / "run.json")
    handoff = tmp_path / "run.handoff.json"
    assert json_path.exists() and handoff.exists()
    assert json.loads(handoff.read_text())["format"] == HANDOFF_FORMAT


def test_export_without_handoff_writes_one_file(tmp_path: Path):
    model = torch.nn.Linear(6, 3)
    results = Benchmark(
        dataset=(torch.randn(12, 6), torch.randint(0, 3, (12,))),
        models={"m": model},
        config=BenchmarkConfig(experiment="plain", timing=FAST),
    ).run()
    results.export(tmp_path / "run.json")
    assert not (tmp_path / "run.handoff.json").exists()


# ---------------------------------------------- reported-activity plumbing
def test_reported_totals_override_partial_raster():
    """Adapters that count all layers must not be under-reported by a raster."""
    from neurobench._core.metrics.activity import compute_activity_metrics

    raster = np.zeros((4, 2, 3))  # 2 rasters, 2 neurons
    if raster.size:
        raster[0, 0, 0] = 1  # one visible spike
    metrics = compute_activity_metrics(
        raster, fan_out=5, reported={"total_spikes": 100.0, "neuron_updates": 999}
    )
    assert metrics.total_spikes == 100.0
    assert metrics.neuron_updates == 999
    assert metrics.synaptic_operations == 500  # 100 spikes x fan_out
    assert metrics.spike_density == pytest.approx(100.0 / (4 * 2 * 3))


def test_synthesised_activity_without_raster():
    class CountingAdapter(torch.nn.Module):
        kind = "snn"
        timesteps = 1

    # goes through the runner helper via a real adapter:
    from neurobench._core.adapters.base import AdapterMetadata, InferenceOutput, ModelAdapter

    class NoRasterSNN(ModelAdapter):
        kind = "snn"

        def __init__(self):
            super().__init__(torch.nn.Linear(4, 3))
            self.timesteps = 5
            self.metadata = self.describe()

        def prepare_inputs(self, inputs):
            return inputs

        def infer(self, inputs):
            n = len(inputs)
            return InferenceOutput(
                logits=np.zeros((n, 3)),
                spikes=None,
                timesteps=5,
                extra={"total_spikes": 50.0, "neuron_updates": 100, "batch": n},
            )

        def describe(self):
            return AdapterMetadata(
                name="noraster", kind="snn", state_bytes=0,
                extra={"timesteps": 5, "spiking_neurons": 3},
            )

    results = Benchmark(
        dataset=(torch.randn(10, 4), torch.randint(0, 3, (10,))),
        models={"noraster": NoRasterSNN()},
        config=BenchmarkConfig(experiment="no_raster", timing=FAST),
    ).run()
    activity = results["noraster"].activity
    assert activity is not None
    # 10 samples fit in one batch, so the single pass reports 50 in total
    assert activity["total_spikes"] == 50.0
    assert activity["neuron_updates"] == 100
    assert results["noraster"].estimated_energy_mj is not None
    assert not results["noraster"].errors


# --------------------------------------------------------- real packages (skip)
def test_real_neuroaudio_round_trip():
    pytest.importorskip("neuroaudio")
    # Public entry points first; fall back to the internal layout of older
    # checkouts where the curated API did not exist yet.
    try:
        from neuroaudio import ANNConfig, SNNConfig, build_encoder
        from neuroaudio.api import ANNModel, SNNModel
    except ImportError:
        from neuroaudio._core.encoding.encoders import build_encoder
        from neuroaudio._core.models.ann import ANNConfig, ANNModel
        from neuroaudio._core.models.snn import SNNConfig, SNNModel

    from neurobench.integrations.neuroaudio import build_neuroaudio_benchmark

    rng = np.random.default_rng(0)
    features = rng.normal(size=(32, 16, 10)).astype(np.float32)
    labels = rng.integers(0, 4, 32)
    encoder = build_encoder({"encoder": "rate", "steps": 6}).fit(features)
    neurons = int(getattr(encoder, "num_neurons", features.shape[1]))
    ann = ANNModel(ANNConfig(input_dim=160, num_classes=4, hidden=(8,)))
    snn = SNNModel(SNNConfig(input_dim=neurons, num_classes=4, hidden=(8,), time_slices=1,
                             backend="native"))
    results = build_neuroaudio_benchmark(
        ann=ann, snn=snn, encoder=encoder, features=features, labels=labels, repetitions=2
    ).run()
    assert not results["SNN"].errors
    assert results["SNN"].spike_count is not None


def test_real_sensor2spike_encoder_comparison():
    pytest.importorskip("sensor2spike")
    from neurobench.integrations.sensor2spike import encoder_comparison_benchmark

    rng = np.random.default_rng(0)
    windows = rng.normal(size=(8, 40, 3))
    labels = rng.integers(0, 2, 8)
    results = encoder_comparison_benchmark(
        encoders={"rate": "rate", "threshold": "threshold"},
        signals=windows,
        labels=labels,
        fs=100.0,
        repetitions=2,
    ).run()
    assert not results["rate"].errors
    assert results["threshold"].spike_count is not None


def test_real_spikeforge_deployability():
    pytest.importorskip("spikeforge")
    from neurobench.integrations.spikeforge import deployability_check

    model = torch.nn.Sequential(torch.nn.Linear(8, 4))
    verdict = deployability_check(model, precision="int8", example_inputs=(torch.rand(2, 8),))
    assert "deployable" in verdict
    assert "resources" in verdict
    assert verdict["precision"] == "int8"
