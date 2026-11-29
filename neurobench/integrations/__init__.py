"""Integrations with sibling neuromorphic projects.

The specification names three initial integration targets. Each bridge lives in
its own module and imports its dependency lazily, so NeuroBench itself keeps
working when none of them is installed:

==============  ===========================  ====================================
Project         Module                       What the bridge does
==============  ===========================  ====================================
NeuroAudio      :mod:`.neuroaudio`           Benchmarks its ANN/SNN audio
                                             classifiers through its own spike
                                             encoder; adapters for encoder-only
                                             comparison.
Sensor2Spike    :mod:`.sensor2spike`         Benchmarks encoders and readout
                                             backends against their real
                                             ``SpikeEncoder``/``SNNBackend``
                                             contracts.
SpikeForge      :mod:`.spikeforge`           Attaches IR/hardware resource
                                             analysis and deployability gates to
                                             benchmark results.
All             :mod:`._bridge`              Converts results into each project's
                                             native report format plus one
                                             portable handoff document.
==============  ===========================  ====================================

Quick status check::

    >>> from neurobench.integrations import status
    >>> {name: s.available for name, s in status().items()}
    {'neuroaudio': True, 'sensor2spike': True, 'spikeforge': False}
"""

from __future__ import annotations

from typing import Any

from neurobench.integrations._bridge import (
    HANDOFF_FORMAT,
    attach_to_analysis_report,
    export_handoff,
    handoff_document,
    merge_into_neuroaudio_export,
    to_neuroaudio_payload,
    to_neuroaudio_record,
    to_sensor2spike_metrics,
    to_spikeforge_attachment,
)
from neurobench.integrations._deps import (
    INSTALL_HINTS,
    IntegrationStatus,
    IntegrationUnavailable,
    describe_dependencies,
    ensure_local_checkout,
    inspect_integration,
)

#: Names of the supported integrations.
INTEGRATIONS = ("neuroaudio", "sensor2spike", "spikeforge")


def status() -> dict[str, IntegrationStatus]:
    """Availability report for every supported integration."""
    return describe_dependencies(INTEGRATIONS)


def available() -> list[str]:
    """Names of the integrations importable in this environment."""
    return [name for name, report in status().items() if report.available]


def require(name: str) -> Any:
    """Import an integration module, raising an actionable error when missing.

    >>> require("spikeforge").compile_and_analyze(model)
    """
    if name not in INTEGRATIONS:
        raise ValueError(f"Unknown integration {name!r}; expected one of {INTEGRATIONS}")
    check = inspect_integration(name)
    if not check.available:
        raise IntegrationUnavailable(name, detail=check.detail)
    if name == "neuroaudio":
        from neurobench.integrations import neuroaudio as module
    elif name == "sensor2spike":
        from neurobench.integrations import sensor2spike as module
    else:
        from neurobench.integrations import spikeforge as module
    return module


__all__ = [
    "HANDOFF_FORMAT",
    "INSTALL_HINTS",
    "INTEGRATIONS",
    "IntegrationStatus",
    "IntegrationUnavailable",
    "attach_to_analysis_report",
    "available",
    "describe_dependencies",
    "ensure_local_checkout",
    "export_handoff",
    "handoff_document",
    "inspect_integration",
    "merge_into_neuroaudio_export",
    "require",
    "status",
    "to_neuroaudio_payload",
    "to_neuroaudio_record",
    "to_sensor2spike_metrics",
    "to_spikeforge_attachment",
]
