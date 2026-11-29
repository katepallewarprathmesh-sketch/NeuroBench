"""Run one end-to-end NeuroBench experiment and write a browsable gallery.

This is the "show me it works" script: one command produces a directory you can
open in a browser and walk through, covering every layer of the framework:

1. classification metrics on a real (synthetic but learnable) dataset
2. latency, with an explicit measurement boundary
3. memory: parameters, runtime state, activation estimate
4. SNN activity: spikes, rates, neuron updates, synaptic operations
5. energy from a configurable cost profile
6. Pareto analysis and rankings
7. export to JSON/CSV plus figures
8. the integration handoff document for the three sibling projects
9. the encoder comparison, if Sensor2Spike is importable

Usage::

    python examples/demo_gallery.py                 # writes demo_output/
    python examples/demo_gallery.py --open          # ...and opens index.html
    python examples/demo_gallery.py --only-suite    # run just the CLI suite

Everything is seeded, so two runs produce the same numbers.
"""

from __future__ import annotations

import argparse
import html
import json
import platform
import sys
import webbrowser
from datetime import datetime, timezone
from pathlib import Path

# Allow running the examples directly from a source checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from neurobench import Benchmark, BenchmarkConfig, plot_all
from neurobench._core.benchmark.configuration import TimingConfig
from neurobench._core.visualization.pareto import plot_accuracy_latency
from neurobench.integrations import handoff_document, status
from neurobench._core.adapters.snn import SNNAdapter
from neurobench.benchmarks.models import (
    RateEncodedSNN,
    ReferenceANN,
    ReferenceSNN,
    make_batches,
    synthetic_classification_data,
    train_classifier,
)

SEED = 42


# --------------------------------------------------------------------- data
SAMPLES = 512
INPUT_SIZE = 64
CLASSES = 10
EPOCHS = 6


def train_models(train_batches):
    """Train the two graded-output models on the same batches.

    Untrained networks sit at chance on ten classes, which would make every
    metric below meaningless. The models are small and the task separable, so
    a few epochs are enough for the accuracy column to describe a real effect.

    ``RateEncodedSNN`` is deliberately left untrained: it returns a spike
    raster rather than logits, and the reference training loop optimises
    logits. It joins the benchmark as the execution-strategy comparison (the
    same weights shape, driven in a single call instead of step by step), so
    its accuracy is expected to be chance while its activity is real.
    """
    torch.manual_seed(SEED)
    ann = ReferenceANN(input_size=INPUT_SIZE, classes=CLASSES)
    torch.manual_seed(SEED)
    snn = ReferenceSNN(input_size=INPUT_SIZE, classes=CLASSES, timesteps=16)
    torch.manual_seed(SEED)
    encoded = RateEncodedSNN(input_size=INPUT_SIZE, classes=CLASSES, timesteps=16)

    histories = {
        "ANN": train_classifier(ann, train_batches, epochs=EPOCHS),
        # Lower output threshold so surrogate gradients can move the spiking
        # output layer off zero during a short training run.
        "SNN": train_classifier(snn, train_batches, epochs=EPOCHS, snn=True),
    }
    models = {
        "ANN": ann,
        # The SNN was trained against its readout membrane potential, so decode
        # that. Counting output spikes (the default) discards sub-threshold
        # evidence and scores at chance.
        "SNN": SNNAdapter(snn, decode="membrane"),
        "SNN-raster": encoded,
    }
    return models, histories


# ------------------------------------------------------------------- runner
def run_benchmark(verbose: bool = True):
    inputs, targets = synthetic_classification_data(
        samples=SAMPLES, input_size=INPUT_SIZE, classes=CLASSES, seed=SEED
    )
    split = SAMPLES // 2
    train_inputs, train_targets = inputs[:split], targets[:split]
    test_inputs, test_targets = inputs[split:], targets[split:]
    train_batches = make_batches(
        train_inputs, train_targets, batch_size=64, shuffle=True, seed=SEED
    )

    models, histories = train_models(train_batches)
    if verbose:
        for name, losses in histories.items():
            curve = " -> ".join(f"{loss:.3f}" for loss in losses)
            print(f"  trained {name:<11} loss {curve}")
    config = BenchmarkConfig(
        experiment="demo_gallery",
        dataset_name="gaussian-blobs",
        dataset_version="1",
        dataset_split="test",
        seed=SEED,
        batch_size=64,
        energy_profile="lif_cpu_reference",
        simulation_timestep=1e-3,
        timing=TimingConfig(warmup_iterations=2, repetitions=15),
        integration_handoff=True,
    ).validate()
    benchmark = Benchmark(dataset=(test_inputs, test_targets), models=models, config=config)
    return benchmark.run()


# -------------------------------------------------------------------- write
def _table(rows: list[list[str]], header: list[str]) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in header)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _figure(name: str, title: str, relpath: str) -> str:
    return (
        f'<figure><figcaption>{html.escape(title)}</figcaption>'
        f'<img src="{relpath}" alt="{html.escape(name)}"></figure>'
    )


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def write_report(results, out: Path) -> Path:
    """Assemble a single self-contained HTML page around the generated files."""
    comparisons = results.compare()
    rankings = results.rankings()
    figures = sorted((out / "figures").glob("*.png"))

    overview = _table(
        [
            ["experiment", results.experiment],
            ["dataset", results.dataset],
            ["seed", results.seed],
            ["models", ", ".join(results.model_names)],
            ["neurobench", results.version],
            ["python", platform.python_version()],
            ["torch", torch.__version__],
            ["numpy", np.__version__],
            ["generated", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")],
        ],
        ["field", "value"],
    )

    rows = []
    for model in results:
        rows.append(
            [
                model.name,
                model.kind,
                _fmt(model.accuracy),
                _fmt(model.latency.get("mean_ms")),
                _fmt(model.memory_bytes),
                _fmt(model.spike_count),
                _fmt(model.estimated_energy_mj, 3),
                "yes" if model.errors else "no",
            ]
        )
    summary = _table(
        rows,
        ["model", "kind", "accuracy", "latency ms", "memory B", "spikes", "energy mJ", "errors"],
    )

    rank_rows = [[name, _fmt(score)] for name, score in rankings]
    ranking = _table(rank_rows, ["model", "accuracy"])

    activity = []
    for model in results:
        if not model.activity:
            continue
        activity.append(
            [
                model.name,
                _fmt(model.activity.get("total_spikes"), 6),
                _fmt(model.activity.get("spikes_per_neuron")),
                _fmt(model.activity.get("firing_rate")),
                _fmt(model.activity.get("spike_density")),
                _fmt(model.activity.get("neuron_updates"), 7),
                _fmt(model.activity.get("synaptic_operations"), 7),
                _fmt(model.activity.get("timesteps"), 3),
            ]
        )
    activity_table = (
        _table(
            activity,
            ["model", "total spikes", "spikes/neuron", "firing rate", "density",
             "neuron updates", "synaptic ops", "timesteps"],
        )
        if activity
        else "<p>No spiking model in this run.</p>"
    )

    energy = _table(
        [
            [
                model.name,
                _fmt(model.energy.get("total_mj"), 4),
                _fmt(model.energy.get("profile")),
                _fmt(model.energy.get("macs"), 7),
                _fmt(model.energy.get("synaptic_events"), 7),
            ]
            for model in results
            if model.energy
        ],
        ["model", "total mJ", "profile", "MACs", "synaptic events"],
    )

    handoff = handoff_document(results)
    handoff_rows = [
        [name, ", ".join(sorted(section))] for name, section in handoff["models"].items()
    ]
    handoff_table = _table(handoff_rows, ["integration", "models present"])

    files = sorted(p.relative_to(out) for p in out.rglob("*") if p.is_file())
    file_table = _table([[str(f)] for f in files], ["file"])

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>NeuroBench demo — {html.escape(results.experiment)}</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{ font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         max-width: 1100px; margin: 0 auto; padding: 2.5rem 1.5rem 5rem; }}
  h1 {{ font-size: 1.9rem; margin: 0 0 .3rem; letter-spacing: -.02em; }}
  h2 {{ font-size: 1.15rem; margin: 2.4rem 0 .7rem; padding-bottom: .35rem;
        border-bottom: 1px solid rgba(128,128,128,.3); }}
  .sub {{ opacity: .7; margin: 0 0 1.5rem; }}
  table {{ border-collapse: collapse; width: 100%; font-size: .9rem; margin: .4rem 0 0; }}
  th, td {{ text-align: left; padding: .42rem .6rem;
            border-bottom: 1px solid rgba(128,128,128,.22); }}
  th {{ font-weight: 600; opacity: .75; font-size: .8rem; text-transform: uppercase;
        letter-spacing: .04em; }}
  tbody tr:hover {{ background: rgba(128,128,128,.09); }}
  figure {{ margin: 0; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr));
           gap: 1rem; }}
  .grid figure {{ background: rgba(128,128,128,.07); border-radius: 10px; padding: .6rem; }}
  .grid img {{ width: 100%; height: auto; border-radius: 6px; display: block; }}
  figcaption {{ font-size: .82rem; opacity: .75; margin-bottom: .45rem; font-weight: 600; }}
  pre {{ background: rgba(128,128,128,.11); padding: .9rem 1rem; border-radius: 8px;
         overflow-x: auto; font-size: .82rem; line-height: 1.45; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .note {{ border-left: 3px solid #6aa9ff; padding: .7rem 1rem; margin: 1rem 0;
           background: rgba(106,169,255,.1); border-radius: 0 8px 8px 0; }}
</style></head>
<body>
<h1>NeuroBench local demo</h1>
<p class="sub">Every number on this page was measured by this run, on this machine,
with seed {results.seed}. Nothing is illustrative.</p>

<h2>Run</h2>
{overview}

<h2>Comparison</h2>
<pre><code>{html.escape(comparisons)}</code></pre>

<h2>Summary</h2>
{summary}

<h2>Ranking</h2>
{ranking}

<h2>Spiking activity</h2>
{activity_table}

<h2>Energy</h2>
{energy}
<div class="note">Energy is a model-based estimate from the configured cost profile,
not a measurement of the silicon. Compare models within one profile, never across profiles.</div>

<h2>Figures</h2>
<div class="grid">
{"".join(_figure(f.stem, f.stem.replace("_", " "), str(Path("figures") / f.name)) for f in figures)}
</div>

<h2>Integration handoff</h2>
<p>The same run, expressed in each sibling project's own report shape
(<code>results.handoff.json</code>).</p>
{handoff_table}

<h2>Files</h2>
{file_table}

<h2>Read the results back</h2>
<pre><code>from neurobench import BenchmarkResults

results = BenchmarkResults.load("{out.name}/results.json")
print(results.compare())
print(results.model_names)</code></pre>
</body></html>
"""
    index = out / "index.html"
    index.write_text(page, encoding="utf-8")
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="demo_output", help="output directory")
    parser.add_argument("--open", action="store_true", help="open the gallery in a browser")
    args = parser.parse_args()

    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)

    print("NeuroBench local demo")
    print("=" * 60)
    print(f"python {platform.python_version()} · torch {torch.__version__} · seed {SEED}")
    integrations = status()
    print(
        "integrations:",
        ", ".join(f"{n}={s.version or 'missing'}" for n, s in integrations.items()),
    )
    print()

    print(f"Training ANN and SNN on {SAMPLES // 2} samples, {EPOCHS} epochs each")
    print("(SNN-raster is measured untrained: it returns a raster, not logits)")
    results = run_benchmark()
    print()
    print(results.compare())
    print()

    json_path = results.export(out / "results.json")
    print(f"wrote {json_path.relative_to(Path.cwd()) if json_path.is_relative_to(Path.cwd()) else json_path}")
    produced = plot_all(results, out / "figures")
    plot_accuracy_latency(results, out / "figures" / "pareto_accuracy_latency.png")
    print(f"wrote {len(produced) + 1} figures to {out / 'figures'}")

    handoff = out / "results.handoff.json"
    if handoff.exists():
        document = json.loads(handoff.read_text())
        print(f"wrote {handoff.name} ({', '.join(document['integrations'])})")

    index = write_report(results, out)
    print(f"wrote {index}")

    for model in results:
        if model.errors:
            print(f"  ! {model.name}: {len(model.errors)} error(s): {model.errors[0]}")

    print()
    print(f"Open the gallery:  file://{index}")
    if args.open:
        webbrowser.open(index.as_uri())


if __name__ == "__main__":
    main()
