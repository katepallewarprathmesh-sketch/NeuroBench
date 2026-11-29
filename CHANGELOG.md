# Changelog

All notable changes to NeuroBench are documented here.
The project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- **Integration layer** (`neurobench.integrations`) bridging three sibling
  projects, with lazy imports and actionable `IntegrationUnavailable` errors.
  `status()`/`available()` report what is importable; `require()` returns a
  module or raises with the exact install command.
- **NeuroAudio adapter** — `NeuroAudioSNNAdapter` and `SpikeEncoderAdapter` plus
  `build_neuroaudio_benchmark`. Activity is taken from NeuroAudio's authoritative
  `total_spikes` / `neuron_updates` / `layer_spikes` counters, because
  `SNNOutput.spike_counts` holds the graded readout current rather than binary
  spikes. Encoding is inside the latency boundary by default; a binary raster is
  optional and used only for visualisation.
- **Sensor2Spike adapters** — `Sensor2SpikeEncoderAdapter` benchmarks an encoder
  by spike budget, latency, memory and energy; `Sensor2SpikeBackendAdapter`
  benchmarks a fitted readout behind a fixed encoder. Encoders accept windows
  shaped `(B, n_samples, n_channels)`, matching the `SpikeTrain` contract.
- **SpikeForge bridge** — `resource_report` joins IR resource estimates with
  measured results; `deployability_check` / `require_deployable` turn the
  compatibility verdict into a CI gate; `profile_comparison` sweeps precision
  and hardware profiles.
- **Result bridges** — `to_neuroaudio_record`, `to_neuroaudio_payload`,
  `merge_into_neuroaudio_export`, `to_sensor2spike_metrics`,
  `to_spikeforge_attachment` and `attach_to_analysis_report` convert a
  `BenchmarkResults` into each project's native report shape.
- **Handoff document** — `BenchmarkConfig(integration_handoff=True)` writes
  `<name>.handoff.json` next to any export; `handoff_document` and
  `export_handoff` expose the same conversion directly.
- **Reported activity** — adapters may supply authoritative all-layer spike
  counts through `InferenceOutput.extra`; `compute_activity_metrics(reported=...)`
  uses them for totals and recomputes rates/densities, and the energy model
  consumes the same counts.

- **Tests** — 30 new integration tests (contract tests against stand-ins that
  run everywhere, plus real-package tests that skip when a sibling is absent).
  Suite total: 161 without the sibling packages, 164 with all three installed.

### Changed

- Optional extras `neuroaudio`, `sensor2spike`, `spikeforge` and `integrations`
  added; `dev` now includes `pyflakes`.
- `SNNAdapter` docs clarify that `InferenceOutput.spikes` is a binary raster and
  that partial rasters should not be treated as the full activity budget.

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
