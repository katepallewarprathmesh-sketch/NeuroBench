# NeuroBench

A reusable benchmarking and evaluation framework for comparing conventional
artificial neural networks (ANNs) and spiking neural networks (SNNs).

NeuroBench gives both model families one evaluation interface and reports the
metrics that actually differ between them: classification quality, inference
latency, memory footprint, event-driven spiking activity and configurable
energy estimates. Every run is seeded, every measurement boundary is explicit,
and every result document is exportable.

- **Language:** Python (>= 3.10) · **Framework:** PyTorch · **Hardware needed:** none (CPU simulation)

---

## Why a separate framework

Accuracy alone cannot compare an ANN and an SNN. SNNs emit sparse temporal
spike events, ANNs perform dense multiply-accumulates, and their memory and
latency profiles differ in kind, not only in degree. NeuroBench fixes the
experimental protocol so that those differences are measured the same way every
time:

| Question | Metric family |
| --- | --- |
| How accurate is the model? | accuracy, precision, recall, F1, confusion matrix, top-k |
| How fast is one inference? | mean / median / p95 latency, throughput |
| How large is the model and its runtime state? | parameter bytes, neuron state bytes, peak process memory |
| How active is the spiking computation? | total spikes, spikes/neuron, firing rate, spike density, synaptic ops |
| What does it cost energetically? | model-based energy from configurable operation costs |

---

## Installation

```bash
git clone https://github.com/katepallewarprathmesh-sketch/NeuroBench.git
cd NeuroBench
python -m venv .venv && source .venv/bin/activate

# CPU-only torch keeps the environment small
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

`matplotlib` (installed via `[dev]` or `[viz]`) is required only for plots.

---

## Quick start

```python
import torch
from neurobench import Benchmark, BenchmarkConfig

# one ANN and one SNN, same data, same protocol
benchmark = Benchmark(
    dataset=(test_inputs, test_labels),
    models={"ANN": ann_model, "SNN": snn_model},
    config=BenchmarkConfig(experiment="ann_vs_snn", dataset_name="my-dataset", seed=42),
)

results = benchmark.run()

print(results.compare())
# model  accuracy  latency_ms  memory_bytes  estimated_energy_mj
# ANN    0.9321    0.4422      102.08 KiB    0.007743
# SNN    0.9023    3.5618      38.54 KiB     0.000690

results.export("results.json")          # also supports "results.csv"
```

Models can be `torch.nn.Module` instances, plain callables, or explicit
adapters. Spiking models are detected from their attributes (`step()`,
`timestep`, surrogate-gradient helpers, recorded spikes); pass
`neurobench.adapters.wrap(model, kind="snn")` to be explicit.

### Full local demo

```bash
python examples/demo_gallery.py
```

Trains the reference models, benchmarks them, and writes `demo_output/`: a
self-contained `index.html` report, every figure, `results.json`/`results.csv`
and the integration handoff document. Open the HTML file in a browser — it needs
no server.

### Readout versus activity

Class scores and spiking activity are separate quantities, and the framework
keeps them separate:

```python
from neurobench._core.adapters.snn import SNNAdapter

models = {
    "ANN": ann,
    # class scores from the readout membrane potential,
    # activity from the recorded spikes
    "SNN": SNNAdapter(snn, decode="membrane"),
}
```

A spike **count** is integer-valued; using it as a class score discards the
sub-threshold evidence the network learned and cannot be trained through. Use
`decode="rate"` only for models that genuinely decode by counting spikes. See
[methodology §6](docs/methodology.md) for the full contract.

### Reference suites

```bash
python -m neurobench.benchmarks --list
python -m neurobench.benchmarks --suite ann_vs_snn --output results/ann_vs_snn
```

Each run writes `results.json`, `results.csv` and a `figures/` directory.

### Experiments and reproducibility

```bash
python experiments/run_all.py --output experiments/results     # all suites + summary.md
python experiments/reproduce.py experiments/results/ann_vs_snn # re-run and diff
```

`reproduce.py` reloads the saved `config.json`, re-executes the suite and
compares each metric against the stored results, tolerating only wall-clock
latency noise:

```
model          metric                     recorded     reproduced   status
ANN            accuracy                          1              1       OK
ANN            memory_bytes                 104528         104528       OK
SNN            spike_count                    4907           4907       OK
SNN            estimated_energy_mj     0.000690238    0.000690238       OK
10/10 comparisons within tolerance
```

---

## Results

Reference suite `ann_vs_snn` (train 3 epochs on a separable toy task, evaluate
256 samples, seed 42, CPU):

| model | accuracy | mean latency | p95 latency | memory | spikes | energy (est.) |
| --- | --- | --- | --- | --- | --- | --- |
| ANN | 1.000 | 0.066 ms | 0.097 ms | 102.1 KiB | — | 7.74 µJ |
| SNN | 0.902 | 3.48 ms | 3.55 ms | 38.5 KiB | 4 907 | 0.69 µJ |

SNN spike density 9.6 %, 51 200 neuron updates and 338 583 estimated synaptic
operations per inference (batch of 64, 20 timesteps, 10 output neurons).

![Accuracy vs latency Pareto frontier](docs/assets/pareto_accuracy_latency.png)

![Spiking activity](docs/assets/spike_activity.png)

The SNN is slower in this simulation because timesteps are unrolled on a CPU:
its advantage is the lower memory footprint and the much smaller estimated
energy per inference once spike-driven synaptic costs replace dense MACs. That
trade-off is exactly the kind of comparison the framework exists to make.

---

## Architecture

```
                 Benchmark (public API)
                          |
                 BenchmarkConfig / EvaluationData
                          |
                    Model adapters  (ANNAdapter | SNNAdapter)
                          |
                  BenchmarkRunner  (9 execution stages)
        +-----------------+------------------+-----------------+
        |                 |                  |                 |
  classification      latency            memory            activity
   metrics            metrics            metrics            metrics
        +-----------------+------------------+-----------------+
                          |
                   Energy estimation (configurable cost profiles)
                          |
                Result aggregation  ->  JSON / CSV / plots
```

Repository layout:

```
neurobench/
  api.py                 public entry point (Benchmark, config, results)
  _core/
    benchmark/           runner, configuration, registry, dataset normalisation
    adapters/            base contract, ANN adapter, SNN adapter, auto-detection
    metrics/             classification, latency, memory, activity, operation counting
    energy/              estimator and cost profiles
    results/             aggregation, comparison, export, Pareto analysis
    visualization/       comparison plots and Pareto diagrams
  benchmarks/            reference ANN/SNN models and named suites
  integrations/          lazy bridges to NeuroAudio, Sensor2Spike and SpikeForge
examples/                quickstart, custom adapter, energy report, integrations
experiments/             run-all driver and reproducibility check
tests/                   unit, integration and regression tests
```

Everything under `_core` is private; `neurobench.api` is the stable surface.

### Execution stages

1. validate configuration → 2. initialise adapters → 3. prepare inputs →
4. warm-up → 5. timed repetitions → 6. collect outputs → 7. compute metrics →
8. aggregate → 9. export.

A failing model is reported in `results["<model>"].errors` and never aborts the
other models in the comparison.

---

## Measurement definitions

**Latency** — `perf_counter` around pure model execution on a representative
batch, after untimed warm-up, with optional CUDA synchronisation. Input
preparation is measured separately when
`TimingConfig(measure_preprocessing=True)` is set. SNN latency includes all
simulation timesteps; `results[...]["metadata"]["extra"]["timesteps"]` records
the horizon.

**Memory** — three distinct quantities are never conflated:

| Figure | Meaning |
| --- | --- |
| `parameter_bytes` | storage of trainable weights |
| `state_bytes` | runtime neuron state (membrane + reset flag per neuron) |
| `peak_process_bytes` | OS high-water mark during the run |

Checkpoint size is *not* reported as inference memory.

**Spike activity** — with spike train `S` of shape `(T, B, N)`:

- total spikes: `S_total = Σ_t Σ_i S_i(t)`
- spike density: `D = S_total / (N · T)`
- firing rate: spikes per neuron per timestep (or Hz when
  `simulation_timestep` is configured)
- neuron updates: `N · T · B`, synaptic operations: `S_total · fan_out`

**Energy** — always a model-based estimate:

```
E_SNN = N_synaptic · E_synaptic + N_neuron · E_neuron + E_memory
E_ANN = N_mac · E_mac + E_memory
```

Costs come from a configurable profile (`ann_float32`, `ann_int8`,
`lif_cpu_reference`) with precision scaling for float16/bfloat16/int8. Default
constants follow published per-operation figures (~4.6 pJ float32 MAC, ~1 pJ
synaptic event, ~10 pJ neuron update). Every estimate carries the disclaimer
that it is not a measurement of physical processor energy.

---

## Extending

Add a model type by implementing `ModelAdapter`
(`initialise`, `reset_state`, `prepare_inputs`, `infer`, `describe`) — see
[`examples/custom_adapter.py`](examples/custom_adapter.py). Add a metric under
`neurobench/_core/metrics/` and register it in
`neurobench/_core/benchmark/registry.py`. Add an energy profile by registering
an `EnergyProfile` factory in `energy_profile_registry`.

```python
from neurobench._core.energy.profiles import EnergyProfile
from neurobench._core.benchmark.registry import energy_profile_registry

energy_profile_registry.register(
    "my_costs",
    lambda: EnergyProfile(
        name="my_costs",
        description="Custom datasheet-derived costs",
        precision="int8",
        mac_pj=0.5,
        synaptic_event_pj=0.2,
        neuron_update_pj=1.5,
    ),
)
```

---

## Testing

```bash
python -m pytest tests -q
```

Coverage includes hand-derived metric values, synthetic spike trains, adapter
behaviour for step/raster/recorded-spike models, configuration validation,
result round-trips, Pareto logic, plot generation, full ANN/SNN/mixed runs and
seed-level reproducibility. The integration contract tests run everywhere;
tests that need a real sibling project skip when it is not installed
(161 tests without them, 164 with all three). CI runs the suite on Python
3.10–3.12 with a CLI smoke test.

---

## Non-goals

NeuroBench does not claim physical power measurements without hardware, does
not predict performance on commercial neuromorphic processors, does not replace
vendor profiling tools, and does not guarantee identical computational
workloads across fundamentally different architectures.

---

## Integrations

NeuroBench is the measurement layer for three sibling projects. Each bridge
imports its dependency lazily, raises an actionable `IntegrationUnavailable`
when it is missing, and converts results into the other project's report
format — so `import neurobench` never requires any of them.

| Project | Adapter | What you get |
| --- | --- | --- |
| [NeuroAudio](https://github.com/katepallewarprathmesh-sketch/NeuroAudio) | `NeuroAudioSNNAdapter`, `SpikeEncoderAdapter` | Seeded ANN-vs-SNN audio comparison with the encoder inside the latency boundary; all-layer spike attribution |
| [Sensor2Spike](https://github.com/katepallewarprathmesh-sketch/sensor2spike) | `Sensor2SpikeEncoderAdapter`, `Sensor2SpikeBackendAdapter` | Encoder comparison by spike budget and latency; readout-backend comparison |
| [SpikeForge](https://github.com/katepallewarprathmesh-sketch/SpikeForge) | `resource_report`, `deployability_check` | IR resource estimates joined to measured performance; deployability as a CI gate |

```python
from neurobench import BenchmarkConfig
from neurobench.integrations import status

status()   # {'neuroaudio': IntegrationStatus(available=True, ...), ...}

results = Benchmark(
    dataset, models,
    BenchmarkConfig(experiment="sweep", integration_handoff=True),
).run()
results.export("out.json")   # also writes out.handoff.json
```

See [docs/integrations.md](docs/integrations.md) for the full guide.

---

## Roadmap

| Phase | Scope | Status |
| --- | --- | --- |
| 1 | Project foundation and public API | done |
| 2 | Model adapter architecture | done |
| 3 | Benchmark execution engine | done |
| 4 | Classification metrics | done |
| 5 | Latency profiling | done |
| 6 | Memory profiling | done |
| 7 | SNN spike activity metrics | done |
| 8 | Energy estimation | done |
| 9 | Result aggregation and export | done |
| 10 | Visualisation and Pareto analysis | done |
| 11 | NeuroAudio, Sensor2Spike and SpikeForge integrations | done |
| 12 | Reproducibility validation | done (see `experiments/reproduce.py`) |

Planned next: hardware-specific energy adapters, distributed experiment sweeps,
a regression database of golden outputs.

See [ROADMAP.md](ROADMAP.md) for details.

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).

**Author:** Prathmesh Katepallewar
