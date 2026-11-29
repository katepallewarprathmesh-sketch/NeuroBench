# Changelog

All notable changes to NeuroBench are documented here.
The project follows [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-11-29

Initial release implementing the benchmarking framework specification.

### Added

- **Public API** — `neurobench.Benchmark`, `BenchmarkConfig`, `BenchmarkResults`
  and a thin `neurobench.api` surface with lazily imported subpackages.
- **Model adapters** — `ANNAdapter` for dense torch/callable models and
  `SNNAdapter` supporting step-driven, recorded-spike and output-raster spiking
  models, plus heuristic auto-detection via `neurobench.adapters.wrap`.
- **Execution engine** — staged runner with warm-up, timed repetitions, per-model
  failure isolation and reproducible seeding.
- **Classification metrics** — accuracy, macro/micro/weighted precision, recall,
  F1, top-k accuracy and confusion matrices.
- **Latency metrics** — mean, median, standard deviation, p95, min/max,
  throughput, optional CUDA synchronisation and separable preprocessing timing.
- **Memory metrics** — parameter, runtime state, activation estimates and
  process/accelerator peak tracking reported as distinct quantities.
- **SNN activity metrics** — total spikes, spikes per neuron, firing rate,
  spike density, neuron updates, synaptic operation estimates and per-timestep
  activity traces.
- **Energy estimation** — configurable cost profiles (`ann_float32`, `ann_int8`,
  `lif_cpu_reference`), precision scaling, MAC counting by forward hooks and
  spike-driven synaptic operation accounting.
- **Results** — aggregation, textual comparison tables, JSON/CSV export,
  load-back, rankings and Pareto frontier analysis.
- **Visualisation** — accuracy, latency, memory, spike activity, temporal
  activity, estimated energy and Pareto trade-off plots.
- **Reference suites** — `ann_vs_snn`, `encoding_comparison`, `precision_study`,
  runnable via `python -m neurobench.benchmarks`.
- **Experiments** — `experiments/run_all.py` for consolidated reports and
  `experiments/reproduce.py` for the reproducibility acceptance check.
- **Tests** — 134 unit, integration and regression tests with hand-derived
  expected values.
- **CI** — pytest matrix on Python 3.10–3.12 with a CLI smoke test.

### Fixed

- Anchored generated-output ignore rules to the repository root so the
  `neurobench/_core/results/` package is tracked in version control.
- Added the missing `neurobench/_core/benchmark/__init__.py` package initialiser.

### Notes

- Energy figures are model-based estimates from configurable operation costs,
  not measurements of physical processor energy.
- Memory reporting deliberately separates checkpoint/parameter size from peak
  inference memory.
