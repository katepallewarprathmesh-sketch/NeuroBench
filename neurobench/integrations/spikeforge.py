"""SpikeForge integration: attach hardware-resource analysis to benchmark runs.

SpikeForge answers a different question from NeuroBench — it extracts a model
into an IR, checks operator support against a hardware profile, and estimates
neurons / synapses / stored weights / memory. NeuroBench answers how the model
performs. Together they describe one architecture:

::

    compile_model(model, precision="int8")      # SpikeForge: what does it cost?
        .analyze()                              # status, resources, issues
    Benchmark(...).run()                        # NeuroBench: how well does it run?
        .export()                               # accuracy, latency, energy

:func:`resource_report` joins the two into a single document, and
:func:`deployability_check` turns SpikeForge's compatibility verdict into a
benchmark-level pass/fail used as a gate in CI.

Example
-------
>>> from neurobench.integrations.spikeforge import deployability_check
>>> verdict = deployability_check(snn_model, results["SNN"], precision="int8")
>>> verdict["deployable"], verdict["issues"]
"""

from __future__ import annotations

from typing import Any, Mapping

from neurobench._core.exceptions import ConfigurationError, NeuroBenchError
from neurobench.integrations._bridge import attach_to_analysis_report, to_spikeforge_attachment
from neurobench.integrations._deps import import_sibling

#: Compatibility states SpikeForge reports that block deployment.
BLOCKING_STATUSES = ("incompatible", "unsupported", "incomplete", "incomplete_analysis")


class SpikeForgeAnalysisError(NeuroBenchError, RuntimeError):
    """Raised when SpikeForge cannot compile or analyse a model."""


def compile_and_analyze(
    model: Any,
    *,
    precision: str = "fp32",
    target: str = "generic_neuromorphic",
    example_inputs: Any | None = None,
    adapter: Any | None = None,
) -> Any:
    """Compile ``model`` with SpikeForge and return its ``AnalysisReport``.

    Parameters
    ----------
    model:
        A torch module (or anything with ``to_spikeforge_ir()`` /
        ``children()``).
    precision:
        ``"fp32"`` or ``"int8"``; int8 quantises stored weights in the IR.
    target:
        ``"generic_neuromorphic"`` or a ``HardwareProfile`` instance.
    example_inputs:
        Tuple of tensors enabling shape propagation during FX tracing.
    adapter:
        Optional SpikeForge graph adapter.
    """
    module = import_sibling("spikeforge")
    try:
        compiled = module.compile_model(
            model,
            precision=precision,
            target=target,
            adapter=adapter,
            example_inputs=example_inputs,
        )
        return compiled.analyze()
    except Exception as exc:  # pragma: no cover - SpikeForge raises many types
        raise SpikeForgeAnalysisError(f"SpikeForge could not analyse the model: {exc}") from exc


def resource_report(
    model: Any,
    result: Any,
    *,
    precision: str = "fp32",
    target: str = "generic_neuromorphic",
    example_inputs: Any | None = None,
) -> dict[str, Any]:
    """Join SpikeForge's hardware analysis with one NeuroBench ``ModelResult``.

    Parameters
    ----------
    model:
        The same model instance that was benchmarked.
    result:
        The ``ModelResult`` for that model from ``BenchmarkResults.models[...]``.

    Returns
    -------
    dict
        ``report.to_dict()`` plus a ``neurobench`` block with measurements and
        a ``comparison`` block highlighting where IR estimates and measured
        figures agree or diverge.
    """
    report = compile_and_analyze(
        model, precision=precision, target=target, example_inputs=example_inputs
    )
    payload = attach_to_analysis_report(report, result)
    payload["comparison"] = _compare(report, result)
    return payload


def _compare(report: Any, result: Any) -> dict[str, Any]:
    """Cross-check IR resource estimates against measured memory/activity."""
    resources = dict(getattr(report, "resources", {}) or {})
    estimated_memory = resources.get("estimated_memory_bytes")
    measured_memory = result.memory.get("parameter_bytes")
    parameter_count = result.metadata.get("parameter_count")

    comparison: dict[str, Any] = {
        "ir_weight_bytes": resources.get("weight_parameter_bytes"),
        "measured_parameter_bytes": measured_memory,
        "ir_parameters": resources.get("stored_weights"),
        "measured_parameters": parameter_count,
        "ir_estimated_memory_bytes": estimated_memory,
        "measured_total_memory_bytes": result.memory_bytes,
    }
    if estimated_memory and measured_memory:
        comparison["memory_ratio_measured_over_ir"] = round(
            float(measured_memory) / float(estimated_memory), 4
        )
    if parameter_count and resources.get("stored_weights"):
        comparison["parameter_ratio_measured_over_ir"] = round(
            float(parameter_count) / float(resources["stored_weights"]), 4
        )
    if result.activity:
        comparison["measured_total_spikes"] = result.activity.get("total_spikes")
        comparison["measured_synaptic_operations"] = result.activity.get("synaptic_operations")
    return comparison


def deployability_check(
    model: Any,
    result: Any | None = None,
    *,
    precision: str = "fp32",
    target: str = "generic_neuromorphic",
    example_inputs: Any | None = None,
    fail_on_warnings: bool = False,
) -> dict[str, Any]:
    """Decide whether a benchmarked model is deployable under a hardware profile.

    Parameters
    ----------
    model:
        Model to analyse with SpikeForge.
    result:
        Optional ``ModelResult`` to attach measurements to.
    fail_on_warnings:
        Treat SpikeForge warnings as blocking (stricter CI gate).

    Returns
    -------
    dict
        ``deployable`` (bool), ``status``, ``issues``, ``warnings``,
        ``resources`` and, when ``result`` is supplied, the joined report.
    """
    report = compile_and_analyze(
        model, precision=precision, target=target, example_inputs=example_inputs
    )
    status = str(getattr(report, "status", "unknown")).lower()
    issues = list(getattr(report, "issues", []) or [])
    warnings = list(getattr(report, "warnings", []) or [])
    blocked = status in BLOCKING_STATUSES or bool(issues)
    if fail_on_warnings and warnings:
        blocked = True

    verdict: dict[str, Any] = {
        "deployable": not blocked,
        "status": status,
        "precision": precision,
        "target": getattr(getattr(report, "compatibility", None), "profile", target),
        "resources": dict(getattr(report, "resources", {}) or {}),
        "issues": issues,
        "warnings": warnings,
        "fail_on_warnings": fail_on_warnings,
    }
    if result is not None:
        verdict["neurobench"] = to_spikeforge_attachment(result)
        verdict["comparison"] = _compare(report, result)
    return verdict


def require_deployable(model: Any, result: Any | None = None, **kwargs: Any) -> dict[str, Any]:
    """Like :func:`deployability_check` but raises when the model is blocked."""
    verdict = deployability_check(model, result, **kwargs)
    if not verdict["deployable"]:
        detail = "; ".join(issue.get("message", str(issue)) for issue in verdict["issues"][:5])
        raise ConfigurationError(
            f"Model is not deployable on {verdict['target']!r} ({verdict['status']}): {detail}"
        )
    return verdict


def profile_comparison(
    model: Any,
    *,
    profiles: Mapping[str, Any] | None = None,
    precision: str = "fp32",
    example_inputs: Any | None = None,
) -> dict[str, dict[str, Any]]:
    """Analyse one model against several hardware profiles.

    ``profiles`` maps a label to a ``HardwareProfile`` (or the name
    ``"generic_neuromorphic"``). The default uses the generic profile at fp32 and
    int8 to show the precision effect on stored weights.
    """
    if profiles is None:
        return {
            "generic_fp32": _analyse_pair(
                model, "fp32", "generic_neuromorphic", example_inputs
            ),
            "generic_int8": _analyse_pair(
                model, "int8", "generic_neuromorphic", example_inputs
            ),
        }
    return {
        label: _analyse_pair(model, precision, profile, example_inputs)
        for label, profile in profiles.items()
    }


def _analyse_pair(model: Any, precision: str, target: Any, example_inputs: Any) -> dict[str, Any]:
    report = compile_and_analyze(
        model, precision=precision, target=target, example_inputs=example_inputs
    )
    return {
        "status": str(getattr(report, "status", "unknown")),
        "resources": dict(getattr(report, "resources", {}) or {}),
        "issues": list(getattr(report, "issues", []) or []),
    }


def describe_spikeforge() -> dict[str, Any]:
    """Availability report for the spikeforge package."""
    from neurobench.integrations._deps import inspect_integration

    return inspect_integration("spikeforge").as_dict()


__all__ = [
    "BLOCKING_STATUSES",
    "SpikeForgeAnalysisError",
    "compile_and_analyze",
    "deployability_check",
    "describe_spikeforge",
    "profile_comparison",
    "require_deployable",
    "resource_report",
]
