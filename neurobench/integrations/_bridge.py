"""Result bridge: convert benchmark results into the sibling projects' formats.

Each sibling project owns its own reporting format. Rather than reaching into
their internals, NeuroBench writes one portable "handoff" document that both
sides can read, and offers thin converters for the native formats that are
stable public API:

* NeuroAudio — ``neuroaudio._core.export.neurobench`` expects *its own* report
  shape, so the bridge produces the flat ``neurobench-compatible`` record
  (``accuracy``, ``macro_f1``, ``inference_latency_ms``, ...) that its exporter
  documents, and can merge it into a NeuroAudio payload.
* sensor2spike — ``TrialResult``/``ExperimentResult`` carry a ``metrics`` dict;
  the bridge flattens results into that dict shape.
* SpikeForge — ``AnalysisReport.to_dict()`` is the anchor; the bridge attaches
  NeuroBench measurements under a ``neurobench`` key.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping

from neurobench._core.exceptions import SerializationError
from neurobench._core.results.aggregation import BenchmarkResults, ModelResult

#: Format identifier written into handoff documents.
HANDOFF_FORMAT = "neurobench.handoff"
HANDOFF_VERSION = 1


def to_neuroaudio_record(result: ModelResult) -> dict[str, Any]:
    """Flatten one model result into NeuroAudio's ``neurobench`` record keys.

    Keys follow ``neuroaudio._core.export.neurobench.to_neurobench_record``:
    ``accuracy``, ``macro_f1``, ``macro_precision``, ``macro_recall``,
    ``model_parameters``, ``model_footprint_mb``, ``inference_latency_ms``,
    ``synaptic_operations``, ``total_spikes``, ``firing_rate``,
    ``neuron_updates``.
    """
    classification = result.classification
    latency = result.latency
    memory = result.memory
    activity = result.activity or {}
    parameter_bytes = memory.get("parameter_bytes")

    record = {
        "model": result.name,
        "encoder": result.metadata.get("extra", {}).get("encoder"),
        "dataset": None,
        "split": None,
        "accuracy": classification.get("accuracy"),
        "macro_f1": classification.get("f1"),
        "macro_precision": classification.get("precision"),
        "macro_recall": classification.get("recall"),
        "model_parameters": result.metadata.get("parameter_count"),
        "model_footprint_mb": (
            round(float(parameter_bytes) / 2**20, 6) if parameter_bytes is not None else None
        ),
        "inference_latency_ms": latency.get("mean_ms"),
        "synaptic_operations": activity.get("synaptic_operations"),
        "total_spikes": activity.get("total_spikes"),
        "firing_rate": activity.get("firing_rate"),
        "neuron_updates": activity.get("neuron_updates"),
        "measured": {
            "platform": latency.get("device"),
            "profiled_on": "model execution only (input preparation excluded)",
            "energy": result.estimated_energy_mj,
            "notes": "energy is a model-based estimate, not measured processor energy",
        },
    }
    if result.energy:
        record["measured"]["energy"] = result.energy.get("total_mj")
        record["measured"]["energy_profile"] = result.energy.get("profile")
    return record


def to_neuroaudio_payload(results: BenchmarkResults) -> dict[str, Any]:
    """Build the ``{"format": "neurobench-compatible", ...}`` payload."""
    return {
        "format": "neurobench-compatible",
        "version": 1,
        "exported": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source": {"experiment": results.experiment, "seed": results.seed},
        "results": {name: to_neuroaudio_record(model) for name, model in results.models.items()},
    }


def to_sensor2spike_metrics(result: ModelResult) -> dict[str, Any]:
    """Flatten one model result into sensor2spike's ``metrics`` mapping."""
    metrics: dict[str, Any] = {
        "accuracy": result.accuracy,
        "f1_macro": result.classification.get("f1"),
        "precision_macro": result.classification.get("precision"),
        "recall_macro": result.classification.get("recall"),
        "latency_ms": result.latency_ms,
        "latency_p95_ms": result.latency_p95_ms,
        "throughput_per_s": result.latency.get("throughput_samples_per_s"),
        "memory_bytes": result.memory_bytes,
        "energy_mj_estimate": result.estimated_energy_mj,
    }
    if result.activity:
        metrics.update(
            {
                "total_spikes": result.activity.get("total_spikes"),
                "firing_rate": result.activity.get("firing_rate"),
                "spike_density": result.activity.get("spike_density"),
                "synaptic_operations": result.activity.get("synaptic_operations"),
                "neuron_updates": result.activity.get("neuron_updates"),
            }
        )
    return {key: value for key, value in metrics.items() if value is not None}


def to_spikeforge_attachment(result: ModelResult) -> dict[str, Any]:
    """Measurement block attached to a SpikeForge ``AnalysisReport.to_dict()``."""
    return {
        "model": result.name,
        "kind": result.kind,
        "measurements": {
            "accuracy": result.accuracy,
            "latency_ms": result.latency_ms,
            "latency_p95_ms": result.latency_p95_ms,
            "memory_bytes": result.memory_bytes,
            "parameter_bytes": result.memory.get("parameter_bytes"),
            "state_bytes": result.memory.get("state_bytes"),
            "estimated_energy_mj": result.estimated_energy_mj,
            "total_spikes": result.spike_count,
            "firing_rate": result.firing_rate,
        },
        "metadata": result.metadata,
    }


def attach_to_analysis_report(report: Any, result: ModelResult) -> dict[str, Any]:
    """Return ``report.to_dict()`` with NeuroBench measurements under ``neurobench``.

    ``report`` is any object exposing ``to_dict()`` — normally a SpikeForge
    ``AnalysisReport``.
    """
    payload = report.to_dict() if hasattr(report, "to_dict") else dict(report)
    payload["neurobench"] = to_spikeforge_attachment(result)
    return payload


def handoff_document(results: BenchmarkResults, *, integrations: list[str] | None = None) -> dict[str, Any]:
    """Portable document every sibling project can consume."""
    return {
        "format": HANDOFF_FORMAT,
        "version": HANDOFF_VERSION,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "integrations": integrations or ["neuroaudio", "sensor2spike", "spikeforge"],
        "experiment": {
            "name": results.experiment,
            "dataset": results.dataset,
            "seed": results.seed,
            "framework_version": results.version,
        },
        "protocol": results.metadata,
        "models": {
            "neuroaudio": {name: to_neuroaudio_record(m) for name, m in results.models.items()},
            "sensor2spike": {name: to_sensor2spike_metrics(m) for name, m in results.models.items()},
            "spikeforge": {name: to_spikeforge_attachment(m) for name, m in results.models.items()},
        },
        "summaries": {name: model.summary() for name, model in results.models.items()},
        "disclaimer": (
            "Latency, memory and energy figures are measured or estimated on the "
            "documented execution environment; energy is a model-based estimate."
        ),
    }


def export_handoff(results: BenchmarkResults, path: str | Path, *, indent: int = 2) -> Path:
    """Write the portable handoff document as JSON."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        payload = handoff_document(results)
        destination.write_text(json.dumps(_clean(payload), indent=indent), encoding="utf-8")
    except (TypeError, ValueError) as exc:
        raise SerializationError(f"Could not serialise handoff document: {exc}") from exc
    return destination


def merge_into_neuroaudio_export(
    neuroaudio_payload: Mapping[str, Any],
    results: BenchmarkResults,
) -> dict[str, Any]:
    """Merge NeuroBench records into an existing NeuroAudio export payload.

    Keys present in ``neuroaudio_payload["results"]`` are kept; NeuroBench only
    adds models that are missing and never overwrites measured values produced
    by NeuroAudio itself.
    """
    merged = json.loads(json.dumps(neuroaudio_payload))  # deep copy, JSON-safe
    existing = merged.setdefault("results", {})
    for name, record in to_neuroaudio_record_map(results).items():
        existing.setdefault(name, record)
    merged["neurobench"] = {
        "experiment": results.experiment,
        "seed": results.seed,
        "exported": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    return merged


def to_neuroaudio_record_map(results: BenchmarkResults) -> dict[str, dict[str, Any]]:
    """Named NeuroAudio records for every model in ``results``."""
    return {name: to_neuroaudio_record(model) for name, model in results.models.items()}


def _clean(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if hasattr(value, "tolist"):
        return _clean(value.tolist())
    if hasattr(value, "item") and callable(getattr(value, "item")):
        try:
            return value.item()
        except Exception:  # pragma: no cover
            return str(value)
    if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
        return None
    return value


__all__ = [
    "HANDOFF_FORMAT",
    "HANDOFF_VERSION",
    "attach_to_analysis_report",
    "export_handoff",
    "handoff_document",
    "merge_into_neuroaudio_export",
    "to_neuroaudio_payload",
    "to_neuroaudio_record",
    "to_sensor2spike_metrics",
    "to_spikeforge_attachment",
]
