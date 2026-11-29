"""Command line entry point: ``python -m neurobench.benchmarks``.

Usage
-----
``python -m neurobench.benchmarks --suite ann_vs_snn --output results/toy``

``--list`` shows every registered suite.
"""

from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path

from neurobench.benchmarks.suites import suite_registry
from neurobench._core.visualization.plots import MATPLOTLIB_AVAILABLE, plot_all


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m neurobench.benchmarks",
        description="Run a built-in NeuroBench benchmark suite and export its results.",
    )
    parser.add_argument("--suite", default="ann_vs_snn", help="name of the benchmark suite to run")
    parser.add_argument(
        "--output",
        default="results/benchmark",
        help="directory for results.json, results.csv and figures",
    )
    parser.add_argument("--seed", type=int, default=42, help="random seed for the suite")
    parser.add_argument("--list", action="store_true", help="list registered suites and exit")
    parser.add_argument("--no-plots", action="store_true", help="skip figure generation")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list:
        for name in suite_registry.names():
            print(name)
        return 0

    factory = suite_registry.get(args.suite)
    supports_seed = "seed" in inspect.signature(factory).parameters
    benchmark = factory(seed=args.seed) if supports_seed else factory()
    results = benchmark.run()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    results.export(output / "results.json")
    results.export(output / "results.csv")

    print(results.compare())
    print(f"\nresults written to {output / 'results.json'}")

    if not args.no_plots and MATPLOTLIB_AVAILABLE:
        produced = plot_all(results, output / "figures")
        from neurobench._core.visualization.pareto import plot_accuracy_latency

        try:
            _, path = plot_accuracy_latency(results, output / "figures" / "pareto_accuracy_latency.png")
            if path is not None:
                produced["pareto_accuracy_latency"] = path
        except Exception as exc:  # pragma: no cover - plotting is best effort
            print(f"pareto plot skipped: {exc}", file=sys.stderr)
        for name, path in produced.items():
            print(f"  figure: {name} -> {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
