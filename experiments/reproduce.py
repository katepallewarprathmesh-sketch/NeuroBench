"""Re-run a saved benchmark configuration and compare against saved results.

This is the reproducibility check from the acceptance criteria: an experiment
stored on disk (configuration + results) can be reloaded and executed again,
then the two result documents are compared metric by metric.

Usage::

    python experiments/reproduce.py experiments/results/ann_vs_snn

The directory must contain ``results.json``. The run uses the saved
configuration and prints a table of recorded vs reproduced values together with
tolerances for the inherently noisy metrics (latency is timing dependent).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neurobench import BenchmarkConfig
from neurobench._core.results.aggregation import BenchmarkResults
from neurobench.benchmarks.suites import suite_registry

#: Metrics compared deterministically (seeded) vs within a tolerance.
EXACT_METRICS = ("accuracy", "spike_count")
NOISY_METRICS = {
    "latency_ms": 0.30,  # 30% relative tolerance for wall-clock timing
    "memory_bytes": 0.0,
    "estimated_energy_mj": 0.0,
}


def compare_results(recorded: BenchmarkResults, reproduced: BenchmarkResults) -> list[dict]:
    """Compare two result documents and return per-model, per-metric rows."""
    rows: list[dict] = []
    for name, model in recorded.models.items():
        if name not in reproduced.models:
            rows.append({"model": name, "metric": "<missing>", "recorded": None, "reproduced": None, "status": "MISSING"})
            continue
        rerun = reproduced.models[name]
        for metric in (*EXACT_METRICS, *NOISY_METRICS):
            expected = getattr(model, metric)
            actual = getattr(rerun, metric)
            status, delta = _status(metric, expected, actual)
            rows.append(
                {
                    "model": name,
                    "metric": metric,
                    "recorded": expected,
                    "reproduced": actual,
                    "delta": delta,
                    "status": status,
                }
            )
    return rows


def _status(metric: str, expected, actual) -> tuple[str, float | None]:
    if expected is None or actual is None:
        return ("SKIP", None)
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        delta = float(actual) - float(expected)
        if metric in NOISY_METRICS:
            tolerance = NOISY_METRICS[metric]
            if expected == 0:
                return ("OK" if abs(delta) < 1e-9 else "DRIFT", delta)
            return ("OK" if abs(delta) / abs(float(expected)) <= tolerance else "DRIFT", delta)
        return ("OK" if abs(delta) < 1e-6 else "DRIFT", delta)
    return ("OK" if expected == actual else "DRIFT", None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", help="directory containing results.json")
    parser.add_argument("--output", default=None, help="optional path for the reproduced JSON")
    args = parser.parse_args(argv)

    directory = Path(args.directory)
    recorded = BenchmarkResults.load(directory / "results.json")

    config_path = directory / "config.json"
    if config_path.exists():
        # Preferred path: rebuild from the exact saved configuration so changes to
        # suite defaults cannot invalidate the reproduction.
        saved = BenchmarkConfig.load(config_path)
        suite_name = _guess_suite(saved.experiment) or _guess_suite(recorded.experiment)
        benchmark = _suite_for_config(suite_name, saved, recorded.seed)
    else:
        suite_name = _guess_suite(recorded.experiment)
        if suite_name is None:
            print(f"cannot map experiment {recorded.experiment!r} to a registered suite")
            return 2
        benchmark = suite_registry.get(suite_name)(seed=recorded.seed)

    reproduced = benchmark.run()

    rows = compare_results(recorded, reproduced)
    _print_rows(rows)

    if args.output:
        Path(args.output).write_text(reproduced.to_json(), encoding="utf-8")

    drifted = [row for row in rows if row["status"] == "DRIFT"]
    print(f"\n{len(rows) - len(drifted)}/{len(rows)} comparisons within tolerance")
    return 1 if drifted else 0


def _suite_for_config(suite_name: str | None, config: BenchmarkConfig, seed: int):
    """Rebuild a suite with its seed, then restore the saved configuration."""
    if suite_name is None:
        raise SystemExit("saved config does not map to a registered suite")
    benchmark = suite_registry.get(suite_name)(seed=seed)
    benchmark.config = config
    return benchmark


def _guess_suite(experiment: str) -> str | None:
    mapping = {
        "toy_ann_vs_snn": "ann_vs_snn",
        "encoding_comparison": "encoding_comparison",
        "precision_study": "precision_study",
    }
    return mapping.get(experiment)


def _print_rows(rows: list[dict]) -> None:
    header = f"{'model':14s} {'metric':20s} {'recorded':>14s} {'reproduced':>14s} {'status':>8s}"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['model']:14s} {row['metric']:20s} "
            f"{_fmt(row['recorded']):>14s} {_fmt(row['reproduced']):>14s} {row['status']:>8s}"
        )


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


if __name__ == "__main__":  # pragma: no cover - entry point
    raise SystemExit(main())
