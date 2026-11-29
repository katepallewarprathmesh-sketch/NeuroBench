"""Run every registered benchmark suite and produce a consolidated report.

Usage::

    python experiments/run_all.py --output experiments/results

The script writes one directory per suite (``results.json``, ``results.csv`` and
``figures/``) plus a cross-suite ``summary.json`` and ``summary.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running from a source checkout without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neurobench._core.visualization.plots import MATPLOTLIB_AVAILABLE, plot_all
from neurobench._core.visualization.pareto import plot_accuracy_latency
from neurobench.benchmarks.suites import suite_registry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="experiments/results", help="output directory")
    parser.add_argument("--seed", type=int, default=42, help="random seed shared by all suites")
    parser.add_argument("--skip-plots", action="store_true", help="do not render figures")
    parser.add_argument(
        "--suite",
        action="append",
        default=None,
        help="restrict to specific suites (repeatable); default is every registered suite",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    suites = args.suite or suite_registry.names()
    summary: dict[str, dict] = {}

    for name in suites:
        factory = suite_registry.get(name)
        print(f"\n=== {name} ===")
        benchmark = factory(seed=args.seed)
        results = benchmark.run()

        suite_dir = output / name
        # Persist the exact configuration used so the run can be reproduced.
        benchmark.config.save(suite_dir / "config.json")
        results.export(suite_dir / "results.json")
        results.export(suite_dir / "results.csv")
        print(results.compare())

        if not args.skip_plots and MATPLOTLIB_AVAILABLE:
            figures = plot_all(results, suite_dir / "figures")
            try:
                _, pareto_path = plot_accuracy_latency(
                    results, suite_dir / "figures" / "pareto_accuracy_latency.png"
                )
                if pareto_path is not None:
                    figures["pareto_accuracy_latency"] = pareto_path
            except Exception as exc:  # pragma: no cover - best effort
                print(f"  pareto plot skipped: {exc}")
            print(f"  {len(figures)} figures written to {suite_dir / 'figures'}")

        summary[name] = {
            "experiment": results.experiment,
            "dataset": results.dataset,
            "seed": results.seed,
            "config_file": str(suite_dir / "config.json"),
            "models": {
                model_name: result.summary() for model_name, result in results.models.items()
            },
            "errors": {
                model_name: result.errors
                for model_name, result in results.models.items()
                if result.errors
            },
        }

    summary_path = output / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output / "summary.md").write_text(_markdown_summary(summary), encoding="utf-8")
    print(f"\nconsolidated summary written to {summary_path}")
    return 0


def _markdown_summary(summary: dict[str, dict]) -> str:
    lines = ["# NeuroBench experiment summary", ""]
    for suite, payload in summary.items():
        lines.append(f"## {suite}")
        lines.append("")
        lines.append(f"Dataset: `{payload['dataset']}` · seed `{payload['seed']}`")
        lines.append("")
        lines.append("| model | accuracy | latency (ms) | memory (bytes) | energy (mJ, est.) |")
        lines.append("| --- | --- | --- | --- | --- |")
        for model, figures in payload["models"].items():
            lines.append(
                "| {model} | {accuracy} | {latency} | {memory} | {energy} |".format(
                    model=model,
                    accuracy=_fmt(figures.get("accuracy")),
                    latency=_fmt(figures.get("latency_ms")),
                    memory=_fmt(figures.get("memory_bytes")),
                    energy=_fmt(figures.get("estimated_energy_mj")),
                )
            )
        if payload["errors"]:
            lines.append("")
            lines.append("Warnings:")
            for model, messages in payload["errors"].items():
                for message in messages:
                    lines.append(f"- `{model}`: {message}")
        lines.append("")
    lines.append("Energy values are model-based estimates, not measured processor energy.")
    lines.append("")
    return "\n".join(lines)


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


if __name__ == "__main__":  # pragma: no cover - entry point
    raise SystemExit(main())
