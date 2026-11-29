# Roadmap

NeuroBench is developed in twelve phases, matching the architecture
specification. Each phase is complete only when its metrics are covered by
hand-validated tests and the public API remains unchanged.

## Phase 1 — Project foundation and public API ✅

- [x] Package layout with a private `_core` and a stable `neurobench.api`
- [x] `Benchmark`, `BenchmarkConfig`, `BenchmarkResults` entry points
- [x] Exception hierarchy for configuration, adapters, metrics, serialisation
- [x] `pyproject.toml` with optional `viz`/`dev` extras

## Phase 2 — Model adapter architecture ✅

- [x] `ModelAdapter` contract (initialise, reset, prepare, infer, describe)
- [x] `ANNAdapter` for torch modules and plain callables
- [x] `SNNAdapter` for step-driven, recorded-spike and output-raster models
- [x] Heuristic detection plus explicit `wrap(model, kind=...)`
- [x] Adapter metadata: parameter count, dtype, size, neuron state memory

## Phase 3 — Benchmark execution engine ✅

- [x] Nine-stage runner (validate → init → prepare → warm-up → timed → collect →
      metrics → aggregate → export)
- [x] Seeded execution for reproducible comparisons
- [x] Per-model error isolation reported in results
- [x] Dataset normalisation (tensors, batches, mappings, indexable datasets)
- [x] Batch-size override and batch order control

## Phase 4 — Classification metrics ✅

- [x] Accuracy, precision, recall, F1 (macro/micro/weighted)
- [x] Confusion matrix and top-k accuracy
- [x] Deterministic decoding shared across model families

## Phase 5 — Latency profiling ✅

- [x] Warm-up iterations excluded from measurement
- [x] Mean, median, standard deviation, p95, min/max, throughput
- [x] Optional CUDA synchronisation around timed regions
- [x] Separable input-preparation timing
- [x] Recorded batch size, device, repetition count and per-sample latencies

## Phase 6 — Memory profiling ✅

- [x] Parameter memory, storage size, runtime state memory
- [x] Peak process memory and accelerator peak (when available)
- [x] Explicit non-equivalence of checkpoint size and inference memory

## Phase 7 — SNN spike activity metrics ✅

- [x] Total spikes, spikes per neuron, firing rate, spike density
- [x] Neuron update count and synaptic operation estimates
- [x] Per-timestep activity traces for plotting

## Phase 8 — Energy estimation ✅

- [x] Generic ANN and SNN cost models
- [x] Configurable, documented profiles with precision scaling
- [x] MAC counting via forward hooks; spike-driven synaptic accounting
- [x] Disclaimer attached to every estimate

## Phase 9 — Result aggregation and export ✅

- [x] Structured result schema matching the specification
- [x] JSON and CSV export, load-back, comparison tables, rankings
- [x] Reproducibility metadata (versions, seed, device, timing methodology)

## Phase 10 — Visualisation and Pareto analysis ✅

- [x] Accuracy, latency, memory, spike activity, temporal activity, energy plots
- [x] Pareto frontiers for accuracy vs latency and accuracy vs estimated energy
- [x] `plot_all` for report generation

## Phase 11 — Sibling project integrations ✅

- [x] Lazy dependency layer with actionable `IntegrationUnavailable` errors
- [x] NeuroAudio: ANN/SNN adapters, encoder-only adapter, all-layer spike
      attribution, encoder-inside-latency boundary
- [x] Sensor2Spike: encoder comparison and readout-backend adapters over the
      real `SpikeEncoder`/`SNNBackend` contracts
- [x] SpikeForge: resource reports joined to measurements, deployability gate
      for CI
- [x] Result bridges back into each project's native report format
- [x] Portable handoff document emitted alongside exports
- [x] Contract tests with stand-ins plus real-package tests that skip when the
      sibling is absent

## Phase 12 — Reproducibility validation ✅

- [x] Fixed seeds across NumPy, Python and torch
- [x] `experiments/reproduce.py` re-runs a saved configuration and diffs metrics
- [x] Deterministic metrics (accuracy, spike counts, memory, energy) verified
      bit-identical across runs

---

## Post-1.0 backlog

- Hardware-specific energy adapters replacing model-based estimates
- Distributed sweeps over encoders, neuron models, network sizes and precisions
- Regression database of golden benchmark outputs for CI
- Optional plotting backend switch (Plotly) for interactive reports
