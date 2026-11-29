# Changelog

All notable changes to NeuroBench are documented here.
The project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed

- **SNN readout was not trainable.** `ReferenceSNN.forward` returned
  accumulated output spike counts, an integer-valued quantity. Training through
  it cannot move the loss below what quantisation allows: the loss plateaued and
  accuracy stayed at chance (0.257 on ten classes) however long training ran.
  `forward` now returns the readout membrane potential, which carries the
  surrogate gradient. Loss goes `1.12 -> 0.0001` and test accuracy reaches 1.000.
  Spike activity is unaffected — every activity metric still comes from real
  recorded spikes.
- **`decode="membrane"` was declared but unimplemented.** `_MEMBRANE_ATTRS` was
  dead code, and it omitted `membrane`, the attribute the reference models use.
  The decode mode is now implemented, checks `membrane` first, and returns the
  **last** populated membrane so the readout layer wins over hidden layers.
- **Stepwise inference leaked state between batches.** `_run_stepwise` neither
  reset membrane state nor ran under `torch.no_grad()`, unlike the monolithic
  path. Results depended on batch order, and autograd graph construction landed
  inside the timed region, inflating latency measurements. It now resets before
  each inference and runs under `no_grad`.
- **`ann_vs_snn` reported a seed-dependent SNN accuracy.** The suite decoded
  spike counts for a model trained on its membrane. It now wraps the SNN with
  `decode="membrane"` and trains for six epochs; SNN accuracy is 1.000 for seeds
  0, 1, 7, 42 and 123 instead of varying run to run.

### Changed

- `neurobench.plot_all` is exported from the package root and from
  `neurobench.api`; figure generation no longer requires importing from
  `neurobench._core.visualization`.
- `BenchmarkResults.model_names` reads as a list and remains callable, so both
  `results.model_names` and `results.model_names()` work.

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

- **`examples/demo_gallery.py`** — trains the reference models, benchmarks them,
  and writes a self-contained HTML report with every figure, table and the
  integration handoff document next to the raw JSON/CSV.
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
