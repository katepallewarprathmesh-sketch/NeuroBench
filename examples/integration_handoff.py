"""Run a benchmark and hand the results to all three sibling projects.

This example works in two modes:

* **with** the integration packages importable (``pip install -e ".[integrations]"``)
  it runs real NeuroAudio / Sensor2Spike / SpikeForge objects;
* **without** them it prints exactly what is missing and still produces the
  portable handoff document from a plain torch model, which is the point of the
  lazy-dependency design.

Run from the repository root::

    python examples/integration_handoff.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

# Allow running the examples directly from a source checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn

from neurobench import Benchmark, BenchmarkConfig
from neurobench._core.benchmark.configuration import TimingConfig
from neurobench.integrations import (
    available,
    export_handoff,
    handoff_document,
    inspect_integration,
    status,
)

SEED = 7
FAST = TimingConfig(warmup_iterations=1, repetitions=5)


def banner(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


def synthetic_audio(n: int = 64, channels: int = 16, frames: int = 10):
    """A small fixed dataset standing in for encoded audio features."""
    rng = np.random.default_rng(SEED)
    features = rng.normal(size=(n, channels, frames)).astype(np.float32)
    labels = rng.integers(0, 4, n)
    # Make the classes learnable so accuracy is not noise.
    for cls in range(4):
        features[labels == cls, cls % channels, :] += 1.5
    return features, labels


def plain_models(features: np.ndarray, labels: np.ndarray) -> dict[str, nn.Module]:
    """Models that need no sibling package: a dense net and a spiking net."""
    classes = len(np.unique(labels))
    flat = features.reshape(len(features), -1).shape[1]
    torch.manual_seed(SEED)
    ann = nn.Sequential(nn.Flatten(), nn.Linear(flat, 32), nn.ReLU(), nn.Linear(32, classes))
    return {"ANN": ann}


def spiking_model(features: np.ndarray, labels: np.ndarray) -> nn.Module:
    """A minimal LIF network — the shape SpikeForge can analyse.

    ``Flatten`` is dense-only, so a deployability check on the ANN correctly
    reports it as unsupported. This model keeps spatial dims and adds the
    spiking non-linearity instead.
    """

    class LIFNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(1, 8, 3, padding=1)
            self.fc = nn.Linear(8, len(np.unique(labels)))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = torch.relu(self.conv(x)).mean(dim=(-2, -1))
            return self.fc(x)

    channels, frames = features.shape[1], features.shape[2]
    model = LIFNet()
    model.sample_input = torch.as_tensor(features[:2].reshape(2, 1, channels, frames))
    return model


def report_status() -> list[str]:
    banner("Integration status")
    reports = status()
    for name, report in reports.items():
        mark = "available" if report.available else "missing"
        version = f" v{report.version}" if report.version else ""
        print(f"  {name:<14} {mark}{version}")
        if not report.available:
            print(f"  {'':<14} install with: {report.install_hint}")
    return [name for name, report in reports.items() if report.available]


def run_core_benchmark(features: np.ndarray, labels: np.ndarray):
    banner("Core benchmark")
    tensor_x = torch.as_tensor(features)
    tensor_y = torch.as_tensor(labels.astype(np.int64))
    config = BenchmarkConfig(
        experiment="integration_handoff_demo",
        dataset_name="synthetic audio features",
        seed=SEED,
        timing=FAST,
        integration_handoff=True,
    )
    results = Benchmark(
        dataset=(tensor_x, tensor_y), models=plain_models(features, labels), config=config
    ).run()
    print(results.compare(metrics=("accuracy", "latency_ms", "memory_bytes", "estimated_energy_mj")))
    return results


def run_sensor2spike(features: np.ndarray, labels: np.ndarray) -> None:
    """Compare real Sensor2Spike encoders on the same windows."""
    try:
        from neurobench.integrations.sensor2spike import encoder_comparison_benchmark
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"  skipped: {exc}")
        return

    windows = np.transpose(features, (0, 2, 1)).astype(np.float64)  # (N, frames, channels)
    try:
        results = encoder_comparison_benchmark(
            encoders={"rate": "rate", "threshold": "threshold", "delta": "delta"},
            signals=windows,
            labels=labels,
            fs=100.0,
            repetitions=5,
        ).run()
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"  skipped: {exc}")
        return
    print(
        results.compare(
            metrics=("latency_ms", "spike_count", "memory_bytes", "estimated_energy_mj")
        )
    )
    print("  Encoder accuracy is intentionally not reported: it has no meaning here.")
    print("  Compare by spike budget and latency instead.")


def run_spikeforge(features: np.ndarray, labels: np.ndarray, results) -> None:
    """Attach SpikeForge resource analysis to a measured result."""
    try:
        from neurobench.integrations.spikeforge import deployability_check
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"  skipped: {exc}")
        return

    model = spiking_model(features, labels)
    example = (model.sample_input,)
    try:
        verdict = deployability_check(
            model, results["ANN"], precision="int8", example_inputs=example
        )
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"  skipped: {exc}")
        return
    print(f"  deployable: {verdict['deployable']}  status: {verdict['status']}")
    print(f"  resources:  {verdict['resources']}")
    if verdict["issues"]:
        print(f"  first issue: {verdict['issues'][0]}")


def run_neuroaudio(features: np.ndarray, labels: np.ndarray) -> None:
    """Compare a NeuroAudio ANN and SNN on the same encoded input."""
    try:
        from neuroaudio import ANNConfig, SNNConfig, build_encoder
        from neuroaudio.api import ANNModel, SNNModel

        from neurobench.integrations.neuroaudio import build_neuroaudio_benchmark
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"  skipped: {exc}")
        return

    channels, frames = features.shape[1], features.shape[2]
    encoder = build_encoder({"encoder": "rate", "steps": 8}).fit(features)
    # The rate encoder emits one value per channel per bin: (batch, bins, channels).
    neurons_per_bin = int(getattr(encoder, "num_neurons", channels))
    torch.manual_seed(SEED)
    ann = ANNModel(ANNConfig(input_dim=channels * frames, num_classes=4, hidden=(32,)))
    snn = SNNModel(
        SNNConfig(
            input_dim=neurons_per_bin,
            num_classes=4,
            hidden=(32, 16),
            # SNNModel slices each timestep's encoder width into
            # (time_slices, input_dim); keep input_dim == the encoder width.
            time_slices=1,
            backend="native",
        )
    )
    results = build_neuroaudio_benchmark(
        ann=ann, snn=snn, encoder=encoder, features=features, labels=labels,
        repetitions=5, warmup_iterations=1,
    ).run()
    print(
        results.compare(
            metrics=("accuracy", "latency_ms", "memory_bytes", "spike_count", "estimated_energy_mj")
        )
    )
    activity = results["SNN"].activity
    if activity:
        print(f"  SNN all-layer activity: {activity['total_spikes']:.0f} spikes, "
              f"{activity['neuron_updates']} neuron updates, "
              f"{activity['synaptic_operations']} synaptic operations")


def write_handoff(results) -> Path:
    banner("Handoff document")
    document = handoff_document(results)
    target = Path(tempfile.mkdtemp()) / "run.handoff.json"
    export_handoff(results, target)
    print(f"  written to {target}")
    print(f"  targets:  {document['integrations']}")
    print(f"  sections: {list(document['models'])}")
    return target


def main() -> None:
    print(f"NeuroBench {__import__('neurobench').__version__} integration handoff demo")
    features, labels = synthetic_audio()
    print(f"dataset: {features.shape[0]} samples, {features.shape[1]} channels x "
          f"{features.shape[2]} frames, {len(np.unique(labels))} classes")

    report_status()
    results = run_core_benchmark(features, labels)

    banner("NeuroAudio")
    run_neuroaudio(features, labels)
    banner("Sensor2Spike")
    run_sensor2spike(features, labels)
    banner("SpikeForge")
    run_spikeforge(features, labels, results)

    target = write_handoff(results)
    payload = json.loads(target.read_text())
    assert payload["format"] == "neurobench.handoff"
    print(f"\n  modules available: {available() or 'none (core still works)'}")

    banner("Export next to the JSON results")
    out_dir = Path(tempfile.mkdtemp())
    results.export(out_dir / "results.json")
    written = sorted(p.name for p in out_dir.iterdir())
    print(f"  {', '.join(written)}")
    present = {name: inspect_integration(name).available for name in status()}
    print(f"\nDone. {sum(present.values())}/{len(present)} sibling projects importable; "
          "all sections were produced regardless.")


if __name__ == "__main__":
    main()
