"""Built-in benchmark suites.

Each suite returns a fully configured :class:`~neurobench.Benchmark` so results
are reproducible from a single command. Suites are registered under short names
that the ``experiments/`` scripts use.
"""

from __future__ import annotations

from typing import Callable

import torch

from neurobench import Benchmark, BenchmarkConfig
from neurobench._core.benchmark.configuration import TimingConfig
from neurobench._core.benchmark.registry import Registry

from neurobench.benchmarks.models import (
    RateEncodedSNN,
    ReferenceANN,
    ReferenceSNN,
    make_batches,
    synthetic_classification_data,
    train_classifier,
)

#: Registry of named benchmark suites.
suite_registry: Registry[Callable[..., Benchmark]] = Registry("benchmark suite")


def ann_vs_snn(
    *,
    samples: int = 512,
    input_size: int = 64,
    classes: int = 10,
    batch_size: int = 64,
    seed: int = 42,
    # Three epochs are enough for the ANN but leave the spiking model's
    # readout converging, which makes the reported SNN accuracy depend on the
    # seed. Six epochs reach the task ceiling for every seed tested (0, 1, 7,
    # 42, 123), so the comparison describes the architecture rather than where
    # training happened to stop.
    epochs: int = 6,
    repetitions: int = 20,
) -> Benchmark:
    """Train an ANN and an SNN on the same toy task and benchmark both."""
    torch.manual_seed(seed)
    inputs, targets = synthetic_classification_data(
        samples=samples, input_size=input_size, classes=classes, seed=seed
    )
    train_inputs, train_targets = inputs[: samples // 2], targets[: samples // 2]
    test_inputs, test_targets = inputs[samples // 2 :], targets[samples // 2 :]

    train_batches = make_batches(
        train_inputs, train_targets, batch_size=batch_size, shuffle=True, seed=seed
    )
    test_batches = make_batches(test_inputs, test_targets, batch_size=batch_size)

    ann = ReferenceANN(input_size=input_size, classes=classes)
    snn = ReferenceSNN(input_size=input_size, classes=classes, timesteps=20)
    train_classifier(ann, train_batches, epochs=epochs)
    # The spiking output layer keeps a lower threshold so surrogate gradients
    # can move it off zero during the short reference training run.
    snn.lif2.threshold = 0.3
    train_classifier(snn, train_batches, epochs=epochs, snn=True)

    config = BenchmarkConfig(
        experiment="toy_ann_vs_snn",
        dataset_name="toy-separable",
        dataset_version="1",
        dataset_split="test",
        seed=seed,
        batch_size=batch_size,
        precision=None,
        timing=TimingConfig(warmup_iterations=2, repetitions=repetitions),
        simulation_timestep=1e-3,
    ).validate()
    # The SNN was trained against its readout membrane potential, so decode the
    # membrane. Decoding the output spike count (the default) throws away the
    # sub-threshold evidence and scores at chance.
    from neurobench._core.adapters.snn import SNNAdapter

    models = {"ANN": ann, "SNN": SNNAdapter(snn, decode="membrane")}
    return Benchmark(dataset=test_batches, models=models, config=config)


def encoding_comparison(*, seed: int = 42, repetitions: int = 20) -> Benchmark:
    """Compare a single-call rate-encoded SNN against the reference SNN.

    Demonstrates how spike encoding and execution strategy influence activity
    and estimated energy at comparable accuracy.
    """
    torch.manual_seed(seed)
    inputs, targets = synthetic_classification_data(samples=256, seed=seed)
    batches = make_batches(inputs, targets, batch_size=64)

    reference = ReferenceSNN(input_size=64, classes=10, timesteps=16)
    reference.lif2.threshold = 0.3
    rate_encoded = RateEncodedSNN(input_size=64, classes=10, timesteps=16)

    config = BenchmarkConfig(
        experiment="encoding_comparison",
        dataset_name="toy-separable",
        dataset_version="1",
        seed=seed,
        energy_profile="lif_cpu_reference",
        timing=TimingConfig(warmup_iterations=1, repetitions=repetitions),
        simulation_timestep=1e-3,
    ).validate()
    return Benchmark(dataset=batches, models={"SNN-step": reference, "SNN-raster": rate_encoded}, config=config)


def precision_study(*, seed: int = 42) -> Benchmark:
    """Compare an ANN in float32 and float16 precision."""
    torch.manual_seed(seed)
    inputs, targets = synthetic_classification_data(samples=256, seed=seed)
    batches = make_batches(inputs, targets, batch_size=64)

    float32_model = ReferenceANN()
    float16_model = ReferenceANN().half()

    config = BenchmarkConfig(
        experiment="precision_study",
        dataset_name="toy-separable",
        dataset_version="1",
        seed=seed,
        precision="float16",
        energy_profile="ann_int8",
    )
    return Benchmark(
        dataset=batches,
        models={"ANN-fp32": float32_model, "ANN-fp16": float16_model},
        config=config,
    )


def register_suites() -> None:
    """Register the built-in suites (idempotent)."""
    for name, factory in (
        ("ann_vs_snn", ann_vs_snn),
        ("encoding_comparison", encoding_comparison),
        ("precision_study", precision_study),
    ):
        if name not in suite_registry:
            suite_registry.register(name, factory)


register_suites()

__all__ = [
    "ann_vs_snn",
    "encoding_comparison",
    "precision_study",
    "register_suites",
    "suite_registry",
]
