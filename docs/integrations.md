# Integrations

NeuroBench is the measurement layer. Each sibling project answers a question
NeuroBench deliberately does not, so the integration goal is to **borrow their
models, encoders and hardware analysis without duplicating them**.

| Project | It answers | NeuroBench adds |
| --- | --- | --- |
| [NeuroAudio](#neuroaudio) | How do ANN and SNN audio classifiers compare on the same encoded input? | A protocol-fixed, seeded comparison whose latency boundary explicitly includes spike encoding |
| [Sensor2Spike](#sensor2spike) | Which spike encoder should I use, and what does it cost? | The same protocol across encoders and readout backends, with a spike budget per encoder |
| [SpikeForge](#spikeforge) | Will this model fit my hardware? | Performance measurements joined to IR resource estimates and a deployability gate |

Every bridge follows the same rules:

- it lives in `neurobench/integrations/`, not in the framework core;
- the sibling package is imported **lazily**, so `import neurobench` never
  requires it;
- a missing package raises `IntegrationUnavailable` (an `ImportError`) that
  prints the exact install command;
- results are converted into the sibling project's own report format, so a
  number measured here is reusable there.

```python
from neurobench.integrations import status, available

status()      # {'neuroaudio': IntegrationStatus(...), ...}
available()   # e.g. ['neuroaudio', 'sensor2spike']
```

`IntegrationStatus` reports `available`, `version`, the imported module path,
`install_hint` and `detail` — enough to print a diagnostic in CI.

## Installing the siblings

```bash
pip install "neuroaudio @ git+https://github.com/katepallewarprathmesh-sketch/NeuroAudio"
pip install "sensor2spike @ git+https://github.com/katepallewarprathmesh-sketch/sensor2spike"
pip install "spikeforge @ git+https://github.com/katepallewarprathmesh-sketch/SpikeForge"
```

During development you can also point at a local checkout without installing:

```python
from neurobench.integrations import ensure_local_checkout
ensure_local_checkout("sensor2spike", "/path/to/sensor2spike/src")
```

## NeuroAudio

`NeuroAudioSNNAdapter` benchmarks a `neuroaudio` SNN as a spiking model, and
`SpikeEncoderAdapter` benchmarks an encoder on its own.

```python
from neuroaudio import ANNConfig, SNNConfig, build_encoder
from neuroaudio.api import ANNModel, SNNModel   # model classes live on neuroaudio.api
from neurobench.integrations.neuroaudio import build_neuroaudio_benchmark

encoder = build_encoder({"encoder": "rate", "steps": 8}).fit(features)   # (N, C, T)
snn = SNNModel(SNNConfig(input_dim=C, num_classes=5, hidden=(32, 16), backend="native"))

results = build_neuroaudio_benchmark(
    ann=ann_model, snn=snn, encoder=encoder,
    features=features, labels=labels, repetitions=20,
).run()

results.compare(metrics=("accuracy", "latency_ms", "spike_count", "estimated_energy_mj"))
results.export("neuroaudio_run.json")
```

`build_encoder` and the config classes are exported from `neuroaudio`; the model
classes are reached through `neuroaudio.api`, as in NeuroAudio's own training
entry points. Encoders are accepted as name strings or config mappings.
### Encoder geometry

`SNNModel.prepare_input` reshapes **each timestep's** encoder width `F` into
`(time_slices, input_dim)` — it slices the feature axis, not time. So the
requirement is `num_neurons // time_slices == input_dim` (and exact
divisibility). The adapter checks this at construction and raises
`ConfigurationError` naming both numbers, instead of letting a mis-sized model
fail several batches into a run. With a rate encoder over 16 channels,
`input_dim=16, time_slices=1` is the direct choice.

### Reading NeuroAudio activity correctly

`SNNOutput.spike_counts` is the **graded readout current**, not a binary spike
raster: values are continuous and can be negative. Summing it as spikes
produces negative spike counts and breaks energy accounting. The adapter
therefore reports activity from NeuroAudio's own counters:

| Field | Meaning |
| --- | --- |
| `total_spikes` | spikes across **all** layers |
| `neuron_updates` | neuron updates across all layers |
| `layer_spikes` | per-layer breakdown |
| `synaptic_operations` | derived from all-layer spikes × fan-out |

A binary raster is only produced when you ask for it
(`include_membrane_raster=True`), by thresholding the membrane potential at its
midpoint — and in that case it is used **only** as a visualisation aid, never as
the source of the reported totals.

Encoding is inside the timed boundary by default, because "how long does this
model take on this audio clip" must include turning audio into spikes. Pass
`include_encoder_in_latency=False` to time the SNN alone.

### Handing results back to NeuroAudio

```python
from neurobench.integrations import to_neuroaudio_payload, merge_into_neuroaudio_export

payload = to_neuroaudio_payload(results)          # {"format": "neurobench-compatible", ...}
merged  = merge_into_neuroaudio_export(existing_export, results)  # existing entries win
```

`to_neuroaudio_record(result)` emits exactly the keys NeuroAudio's own
`export/neurobench.py` writes (`accuracy`, `macro_f1`, `model_parameters`,
`inference_latency_ms`, `synaptic_operations`, `total_spikes`, `firing_rate`,
`neuron_updates`, `measured{...}`), so the two exporters are interchangeable.

## Sensor2Spike

Sensor2Spike owns two extension contracts, and there is one adapter for each.

```python
from sensor2spike import build_encoder, NumpySGDBackend
from neurobench.integrations.sensor2spike import (
    encoder_comparison_benchmark, backend_benchmark,
)

# 1. Which encoder emits the fewest events for the same information?
results = encoder_comparison_benchmark(
    encoders={"rate": "rate", "delta": "delta", "threshold": "threshold"},
    signals=windows,            # (n_windows, n_samples, n_channels)
    labels=labels, fs=100.0, repetitions=20,
).run()

# 2. Which readout backend is best behind one fixed encoder?
encoder = build_encoder("rate", dt_ms=1.0).fit(windows.reshape(-1, n_channels), fs=100.0)
trains = [encoder.transform(window, fs=100.0) for window in windows]
results = backend_benchmark(
    backends={"sgd": NumpySGDBackend(seed=0).fit(trains, labels)},
    encoder=encoder, signals=windows, labels=labels, fs=100.0,
).run()
```

Window shape matters: a Sensor2Spike encoder maps **one window**
`(n_samples, n_channels)` to one `SpikeTrain`, so a NeuroBench batch is
`(B, n_samples, n_channels)`. In a benchmark, accuracy for encoder-only models
is not a meaningful quantity — watch the spike budget instead:

| Encoder | Latency | Spikes | Memory |
| --- | --- | --- | --- |
| threshold | 1.60 ms | 1 176 | 0 B |
| rate | 19.15 ms | 2 499 | 0 B |
| delta | 54.90 ms | 5 663 | 0 B |

*(24 windows of 50 samples × 4 channels, CPU.)* The threshold encoder wins on
both axes here; the rate encoder is the middle ground and delta is the most
expensive. That is the kind of decision the framework exists to make
evidence-based — the ranking is not obvious a priori.

`to_sensor2spike_metrics(result)` returns a flat metrics dict with `None` values
dropped, ready for Sensor2Spike's own comparison tables.

## SpikeForge

SpikeForge compiles a model to its IR, checks operator support against a
hardware profile and estimates neurons, synapses, stored weights and memory.
NeuroBench supplies the measured half of the picture.

```python
from neurobench.integrations.spikeforge import resource_report, deployability_check

report = resource_report(snn, results["SNN"], precision="int8",
                         example_inputs=(torch.rand(1, 1, 28, 28),))
report["comparison"]["memory_ratio_measured_over_ir"]   # 4.0
```

`resource_report` returns SpikeForge's `AnalysisReport.to_dict()` with two
extra blocks: `neurobench` (accuracy, latency, memory, activity) and
`comparison`, which cross-checks IR estimates against measurements — a large
divergence means the IR is not modelling what actually runs.

### Deployability as a CI gate

```python
from neurobench.integrations.spikeforge import require_deployable

require_deployable(snn, results["SNN"], precision="int8",
                   example_inputs=sample_batch,
                   fail_on_warnings=True)   # raises ConfigurationError if blocked
```

`deployability_check` always returns a dict rather than raising:

```python
{
    "deployable": False,
    "status": "incompatible",
    "precision": "int8",
    "target": "generic_neuromorphic",
    "resources": {"neurons": 0, "synapses": 160, "stored_weights": 160,
                  "estimated_memory_bytes": 172},
    "issues": [{"message": "..."}],
    "warnings": [],
    "neurobench": {...},        # only when a ModelResult was supplied
    "comparison": {...},
}
```

Compare profiles in one sweep with `profile_comparison(model)`; the default
analyses the generic profile at fp32 and int8 and shows the stored-weight
effect of quantisation directly — on a two-layer linear model, 688 B at fp32
becomes 172 B at int8.

Note that a verdict is only as meaningful as the model you hand over: a dense
`Flatten`/`Conv2d` stack is reported `incompatible` because the generic
neuromorphic profile has no such operators. That is the feature working, not a
bridge bug — it is exactly the check that keeps a non-deployable model out of
a release.

## The handoff document

One portable document carries a full run to any of the three projects, so a
benchmark can be produced once and consumed anywhere:

```python
from neurobench import Benchmark, BenchmarkConfig

config = BenchmarkConfig(experiment="sweep", integration_handoff=True)
results = Benchmark(dataset, models, config).run()
results.export("out.json")
# also writes out.handoff.json
```

```json
{
  "format": "neurobench.handoff",
  "version": 1,
  "integrations": ["neuroaudio", "sensor2spike", "spikeforge"],
  "experiment": {"name": "sweep", "seed": 42, "device": "cpu"},
  "models": {
    "neuroaudio": {"SNN": {...}},
    "sensor2spike": {"SNN": {...}},
    "spikeforge": {"SNN": {"kind": "snn", "measurements": {...}}}
  }
}
```

`handoff_document(results)` builds it in memory and
`export_handoff(results, path)` writes it, so the same conversion is available
outside the export path (for example to upload a run to a dashboard).

Two invariants make the document safe to consume:

- it is **derived only from measurements already in `BenchmarkResults`**, so it
  can never disagree with the JSON export;
- merging into an existing NeuroAudio export **never overwrites** an entry that
  is already there — measured local numbers win over imported ones.

## Guarantees and limits

- **No hard dependency.** With no sibling installed, `import neurobench`, the
  full test suite and every core benchmark still work.
- **Activity attribution is explicit.** When an adapter reports authoritative
  all-layer counts, those override raster-derived totals; rates and densities
  are recomputed from them so the numbers stay internally consistent.
- **Energy needs an honest count.** Reported spike and synaptic-operation counts
  feed the energy model, so adapter bugs show up as implausible energies rather
  than silent zeros — which is exactly how the `spike_counts` mistake was found.
- **Versions drift.** The bridges target the public contracts of each project
  as of this release; `IntegrationStatus.version` is recorded in every run so a
  result can be traced back to the sibling version that produced it.
