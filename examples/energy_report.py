"""Compare configurable energy-estimation profiles.

The energy model is transparent: every profile documents the assumed cost per
synaptic event, neuron update, MAC and memory access. This example registers a
temporary profile, sweeps several cost assumptions over the same benchmark, and
prints the resulting estimated energy side by side.

Run from the repository root::

    python examples/energy_report.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running the examples directly from a source checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dataclasses

import torch

from neurobench import BenchmarkConfig
from neurobench._core.adapters.ann import ANNAdapter
from neurobench._core.adapters.snn import SNNAdapter
from neurobench._core.benchmark.configuration import TimingConfig
from neurobench._core.benchmark.registry import energy_profile_registry
from neurobench._core.benchmark.runner import BenchmarkRunner
from neurobench._core.benchmark.dataset import EvaluationData
from neurobench._core.energy.profiles import (
    ANN_FLOAT32,
    ANN_INT8,
    LIF_CPU_REFERENCE,
    PRECISION_SCALE,
)
from neurobench.benchmarks.models import (
    ReferenceANN,
    ReferenceSNN,
    make_batches,
    synthetic_classification_data,
    train_classifier,
)


def main() -> None:
    torch.manual_seed(3)
    inputs, targets = synthetic_classification_data(samples=256, input_size=32, classes=5)
    batches = make_batches(inputs, targets, batch_size=64)

    ann = ReferenceANN(input_size=32, classes=5)
    snn = ReferenceSNN(input_size=32, classes=5, timesteps=15)
    snn.lif2.threshold = 0.3
    train_classifier(ann, batches, epochs=2)
    train_classifier(snn, batches, epochs=2, snn=True)

    profiles = {
        "ann_float32 (dense baseline)": ANN_FLOAT32,
        "ann_int8 (quantised)": ANN_INT8,
        "lif_cpu_reference (spiking)": LIF_CPU_REFERENCE,
        "lif_int8 (low-precision spiking)": dataclasses.replace(
            LIF_CPU_REFERENCE, name="lif_int8", precision="int8"
        ),
    }

    # Energy profiling does not need repeated timing; keep the sweep fast.
    timing = TimingConfig(warmup_iterations=0, repetitions=2)
    dataset = EvaluationData(batches)

    print(f"{'profile':34s} {'ANN est. mJ':>12s} {'SNN est. mJ':>12s}")
    print("-" * 62)
    for label, profile in profiles.items():
        energy_profile_registry.register("sweep_profile", lambda p=profile: p, overwrite=True)
        config = BenchmarkConfig(
            experiment="energy_sweep",
            dataset_name="toy-separable",
            energy_profile="sweep_profile",
            metrics=("accuracy", "energy"),
            timing=timing,
        ).validate()

        runner = BenchmarkRunner(config, dataset=dataset)
        runner.add_model("ANN", ANNAdapter(ann))
        runner.add_model("SNN", SNNAdapter(snn))
        results = runner.run()

        ann_energy = results["ANN"].estimated_energy_mj or 0.0
        snn_energy = results["SNN"].estimated_energy_mj or 0.0
        print(f"{label:34s} {ann_energy:12.6f} {snn_energy:12.6f}")

    energy_profile_registry.unregister("sweep_profile")

    print()
    print("Precision scale factors applied to arithmetic costs:")
    for precision, scale in PRECISION_SCALE.items():
        print(f"  {precision:9s} x{scale}")
    print()
    print("All figures are model-based estimates, not measured processor energy.")


if __name__ == "__main__":
    main()
