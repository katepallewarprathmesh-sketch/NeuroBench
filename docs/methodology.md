# Benchmarking methodology

This document defines exactly what NeuroBench measures, where each measurement
starts and stops, and which assumptions back the derived figures. Any change to
these definitions is a breaking change to published results.

## 1. Experiment protocol

1. **Configuration validation** — metrics, timing parameters, precision and
   energy profile are checked before any model runs.
2. **Adapter initialisation** — models enter evaluation mode; runtime neuron
   state is cleared.
3. **Input preparation** — inputs are converted to the model dtype and device.
   This step is *not* part of latency unless `measure_preprocessing=True`.
4. **Warm-up** — `TimingConfig.warmup_iterations` untimed executions let the
   allocator and CPU/GPU clocks settle.
5. **Timed inference** — `TimingConfig.repetitions` executions, each timed with
   `time.perf_counter`, synchronising CUDA when enabled.
6. **Prediction collection** — one full pass over the evaluation set produces
   labels, predictions and, for SNNs, the recorded spike tensors.
7. **Metric computation** → 8. **aggregation** → 9. **export**.

Seeds for Python, NumPy and torch are fixed from `BenchmarkConfig.seed` before
step 2. Model weights are not modified by the benchmark.

## 2. Dataset handling

* A dataset may be `(inputs, targets)`, a mapping with those keys, a list of
  batches, or an indexable object returning batches.
* `batch_size` re-batches the materialised dataset; the original batch order is
  preserved unless `EvaluationData(shuffle=True)` is used.
* Latency and memory are measured on the **first batch** (the representative
  batch), because that is the granularity at which users submit inference work.
  Accuracy and activity are computed over the entire evaluation set.

## 3. Classification metrics

| Metric | Definition |
| --- | --- |
| accuracy | `mean(y_pred == y_true)` |
| precision (class c) | `TPc / (TPc + FPc)` |
| recall (class c) | `TPc / (TPc + FNc)` |
| F1 (class c) | `2·P·R / (P + R)` |
| macro average | unweighted mean over classes |
| micro average | pooled TP / total — equals accuracy |
| weighted average | average weighted by class support |
| top-k accuracy | true label in the k highest scores |

Decoding is performed by the adapter: `argmax` for multi-class logits,
`> 0` for single-output logits. Classes with zero support *and* zero predictions
contribute 0 instead of raising, so degenerate models still produce a row.

## 4. Latency

* Measured on pure model execution after warm-up, on the representative batch.
* Reported: mean, median, standard deviation (sample, `ddof=1`), p95, min, max,
  throughput (`batch_size · 1000 / mean_ms`), and all raw samples.
* CUDA timings synchronise before and after each timed region; asynchronous
  kernel launches are therefore included in the measurement.
* SNN latency covers every simulation timestep executed by the adapter. The
  timestep count and decoding rule are stored in the model metadata.
* Do not compare measurements produced with different timing boundaries (for
  example, with and without preprocessing).

## 5. Memory

Three figures are reported separately and must not be conflated:

| Field | What it captures |
| --- | --- |
| `parameter_bytes` | storage of all trainable parameters at the model dtype |
| `state_bytes` | runtime neuron state per evaluation sample (SNN) |
| `activation_bytes` | optional estimate of intermediate activations |
| `peak_process_bytes` | OS-level process high-water mark during the run |
| `peak_accelerator_bytes` | CUDA allocator peak, when available |

`state_bytes` assumes two values per spiking neuron (membrane potential and the
post-reset flag) at the model precision. Checkpoint file size is **not**
reported as inference memory; it may include optimiser state and compression.

## 6. Spike activity

For a recorded spike tensor `S ∈ {0,1}^{T×B×N}`:

```
S_total   = Σ_t Σ_b Σ_i S[t,b,i]          total spike events
D_spike   = S_total / (N · T)             spike density (batch-averaged)
rate      = S_total / (B · N · T)         spikes per neuron per timestep
rate_Hz   = S_total / (B · N · T · dt)    when dt (simulation_timestep) is set
updates   = N · T · B                     neuron state updates
syn_ops   ≈ S_total · fan_out             synaptic operations
```

`fan_out` is the median width of the model's dense layers, standing in for the
number of post-synaptic targets reached by one spike. The measurement boundary
is the spike tensor returned by the adapter: spikes of internal layers are
included only if the adapter records them.

Per-timestep totals are stored for temporal-activity plots.

### Readout versus activity

Classification and activity measure two different quantities and must not be
conflated:

| | Quantity | Why |
| --- | --- | --- |
| **Accuracy** | class scores | needs sub-threshold evidence, so it must be a continuous value |
| **Activity** | binary spikes | describes event traffic and drives the energy estimate |

A spike count is integer-valued. Using it as the class score throws away every
sub-threshold difference the network learned, and back-propagating through it
gives a gradient that cannot move the loss below what quantisation allows — so
training stalls at chance while the loss curve still looks healthy. This was a
real defect in the reference models: `ReferenceSNN.forward` returned accumulated
counts, and accuracy sat at 0.257 (ten classes) no matter how long it trained.

The convention is therefore:

* **class scores** come from the readout membrane potential,
* **activity** comes from the recorded spikes,
* the adapter's `decode` chooses which readout to use.

`SNNExecutionPlan.decode` supports `"rate"` (sum spike frames — the classic
rate code, suitable for models that genuinely decode by counting), `"last"`
(final returned tensor), `"sum"`, and `"membrane"` (the final readout layer's
membrane potential, read from the module via `_MEMBRANE_ATTRS`). Use
`"membrane"` for any model trained with a membrane readout. The last populated
membrane attribute wins, because earlier ones are hidden layers whose width is
not the class count.

Stepwise execution resets membrane state before the first step of every
inference and runs under `torch.no_grad()`. Without the reset, results depend on
batch order; without `no_grad`, autograd construction lands inside the timed
region and inflates the latency measurement.

## 7. Energy estimation

```
E_SNN = N_synaptic · E_synaptic + N_neuron · E_neuron + E_memory
E_ANN = N_mac · E_mac + E_memory
E_memory = (parameter_bytes / 4 + spike_events) · E_sram     [pJ]
```

Reference constants (per operation, 45 nm CMOS class):

| Operation | Cost | Source |
| --- | --- | --- |
| float32 MAC | 4.6 pJ | Horowitz, ISSCC 2014 (0.9 add + 3.7 multiply) |
| synaptic event | 1.0 pJ | Merolla et al., Science 2014 (TrueNorth class) |
| neuron update | 10 pJ | Merolla et al., Science 2014 |
| SRAM access | 5.0 pJ | Horowitz, ISSCC 2014 |
| DRAM access | 640 pJ | Horowitz, ISSCC 2014 |

Precision scaling multiplies arithmetic costs: float64 ×2.0, float32 ×1.0,
float16/bfloat16 ×0.3, int8/uint8 ×0.12. Memory energy assumes weights stream
once per inference from on-chip SRAM.

MAC counts are collected with forward hooks on `Linear` and convolutional
layers; activation functions, normalisation and pooling are excluded. Models
that are not torch modules fall back to a parameter-derived estimate
(`parameters / 2` MACs per sample).

**Every value is a model-based estimate.** It is useful for relative comparison
under stated assumptions, never as a substitute for physical measurement.

## 8. Reproducibility

A stored experiment directory contains:

```
config.json      exact BenchmarkConfig used
results.json     full result document incl. metadata
results.csv      flat summary
figures/         rendered comparisons
```

`experiments/reproduce.py` reloads `config.json`, re-executes the suite and
compares metrics. Deterministic metrics (accuracy, spike counts, memory,
estimated energy) must match exactly; latency is compared with a 30 % relative
tolerance because wall-clock timing depends on machine load.

## 9. Known limitations

* Latency on a CPU simulator does not predict neuromorphic hardware latency.
* Spike counts depend on recording hooks — layers not recorded are invisible.
* Energy estimates inherit the assumptions in the chosen profile.
* Batch-level memory figures exclude allocator fragmentation beyond the OS
  high-water mark.
