"""Quickstart: benchmark one ANN and one SNN on the same task.

Run from the repository root::

    python examples/quickstart.py

The script trains a small ANN and a small SNN on a toy classification problem,
benchmarks both with the public API, prints the comparison table, exports the
results and saves the comparison figures.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running the examples directly from a source checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathlib import Path

import torch

from neurobench import Benchmark, BenchmarkConfig
from neurobench._core.benchmark.configuration import TimingConfig
from neurobench.benchmarks.models import (
    ReferenceANN,
    ReferenceSNN,
    make_batches,
    synthetic_classification_data,
    train_classifier,
)


def main() -> None:
    torch.manual_seed(0)
    inputs, targets = synthetic_classification_data(samples=512, input_size=64, classes=10)
    train_batches = make_batches(inputs[:256], targets[:256], batch_size=64, shuffle=True)
    test_batches = make_batches(inputs[256:], targets[256:], batch_size=64)

    ann = ReferenceANN(input_size=64, classes=10)
    snn = ReferenceSNN(input_size=64, classes=10, timesteps=20)
    train_classifier(ann, train_batches, epochs=3)
    train_classifier(snn, train_batches, epochs=3, snn=True)

    config = BenchmarkConfig(
        experiment="quickstart_ann_vs_snn",
        dataset_name="toy-separable",
        dataset_version="1",
        seed=0,
        timing=TimingConfig(warmup_iterations=2, repetitions=20),
    )
    results = Benchmark(dataset=test_batches, models={"ANN": ann, "SNN": snn}, config=config).run()

    print(results.compare())
    print()
    print(results.compare(metrics=("accuracy", "latency_ms", "memory_bytes", "spike_count")))

    output = Path("examples/output/quickstart")
    results.export(output / "results.json")
    results.export(output / "results.csv")

    try:
        from neurobench._core.visualization.pareto import plot_accuracy_latency
        from neurobench._core.visualization.plots import plot_accuracy, plot_latency

        plot_accuracy(results, output / "accuracy.png").close()
        plot_latency(results, output / "latency.png").close()
        figure, _ = plot_accuracy_latency(results, output / "pareto.png")
        import matplotlib.pyplot as plt

        plt.close(figure)
        print(f"\nfigures written to {output}")
    except ImportError:
        print("\nmatplotlib not installed; skipping figures")


if __name__ == "__main__":
    main()
