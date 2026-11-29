# Contributing to NeuroBench

## Development setup

```bash
git clone https://github.com/katepallewarprathmesh-sketch/NeuroBench.git
cd NeuroBench
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

For a CPU-only environment, install torch from the CPU index first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

## Running checks

```bash
python -m pytest tests -q          # unit + integration tests
python -m pyflakes neurobench      # import/unused-name checks
python -m neurobench.benchmarks --suite ann_vs_snn --output build/smoke
```

## Repository layout

| Path | Purpose |
| --- | --- |
| `neurobench/` | installable package; `api.py` is the public surface, `_core/` the private implementation |
| `neurobench/benchmarks/` | reference ANN/SNN models and named benchmark suites |
| `examples/` | small runnable scripts for the public API |
| `experiments/` | multi-suite experiment drivers and the reproducibility check |
| `tests/` | unit, integration and regression tests |
| `docs/` | methodology notes and metric definitions |

## Design rules

1. **The public API is `neurobench.Benchmark` + `BenchmarkConfig` + `BenchmarkResults`.**
   Everything under `_core` may change between minor versions.
2. **Measurement boundaries must stay explicit.** Latency measures model execution
   only unless `TimingConfig.measure_preprocessing` is enabled; memory reports
   parameter, state and process figures separately.
3. **Energy values are estimates.** Never present them as measured processor
   energy; the disclaimer travels with every estimate.
4. **New metrics** go under `neurobench/_core/metrics/`, return plain Python
   numbers/containers, and get a unit test with hand-computed expected values.
5. **New model types** should be added as adapters implementing
   `ModelAdapter`, then registered in `neurobench/_core/benchmark/registry.py`.

## Testing expectations

Every metric needs a test whose expected value is derived by hand (not by the
implementation under test). Integration tests must cover:

- an ANN-only benchmark,
- an SNN-only benchmark,
- a mixed comparison,
- deterministic reproducibility for a fixed seed.

## Commit messages

Use imperative, descriptive subjects ("Add spike density metric", "Fix float16
input casting in ANNAdapter").
