"""Software-based energy estimation from operation counts.

The estimator implements the two-part cost model from the specification:

For an SNN::

    E = N_synaptic * E_synaptic + N_neuron * E_neuron + E_memory

For an ANN::

    E = N_mac * E_mac + E_memory

where memory energy is derived from parameter bytes (dense weight streaming)
and, for spikes, from the number of synaptic events. All results are reported in
**millijoules** for readability alongside the raw picojoule totals, and every
document carries the disclaimer that these are model-based estimates.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Mapping

from neurobench._core.benchmark.registry import energy_profile_registry
from neurobench._core.energy.profiles import EnergyProfile
from neurobench._core.exceptions import EnergyEstimationError

#: 1 pJ == 1e-12 J == 1e-9 mJ
_PJ_TO_MJ = 1e-9

DISCLAIMER = (
    "Energy figures are model-based estimates computed from operation counts and "
    "configurable per-operation costs. They are not measurements of physical processor "
    "energy and should only be used for relative architectural comparison."
)


@dataclasses.dataclass
class EnergyEstimate:
    """Estimated energy breakdown for one model, in millijoules."""

    model: str
    kind: str
    profile: str
    compute_mj: float
    memory_mj: float
    communication_mj: float
    total_mj: float
    operations: dict[str, float]
    precision: str
    disclaimer: str = DISCLAIMER

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def resolve_profile(profile: str | EnergyProfile | Mapping[str, Any]) -> EnergyProfile:
    """Resolve a profile name, instance or mapping into a validated profile."""
    if isinstance(profile, EnergyProfile):
        return profile.validate()
    if isinstance(profile, Mapping):
        return EnergyProfile.from_dict(profile).validate()
    if not isinstance(profile, str):
        raise EnergyEstimationError(
            f"Energy profile must be a name, EnergyProfile or mapping; got {type(profile).__name__}"
        )
    try:
        factory = energy_profile_registry.get(profile)
    except Exception as exc:
        raise EnergyEstimationError(str(exc)) from exc
    resolved = factory()
    if not isinstance(resolved, EnergyProfile):  # pragma: no cover - defensive
        raise EnergyEstimationError(f"Profile factory {profile!r} did not return an EnergyProfile")
    return resolved.validate()


def _estimate_memory_energy_mj(profile: EnergyProfile, parameter_bytes: int, spike_events: float) -> float:
    """Energy for streaming parameters and for spike-driven memory traffic.

    Parameter weights are streamed once per inference from SRAM (assumption:
    the working set of a single layer fits on chip). Spike events incur one
    on-chip access each.
    """
    sram = profile.sram_access_pj * profile.scale
    parameter_accesses = parameter_bytes / 4.0  # 32-bit words
    spike_accesses = spike_events
    return (parameter_accesses + spike_accesses) * sram * _PJ_TO_MJ


def estimate_ann_energy(
    model_name: str,
    *,
    mac_operations: int,
    parameter_bytes: int,
    profile: str | EnergyProfile | Mapping[str, Any] = "ann_float32",
    precision: str | None = None,
) -> EnergyEstimate:
    """Estimate ANN inference energy from multiply-accumulate counts."""
    resolved = resolve_profile(profile)
    if precision:
        resolved = dataclasses.replace(resolved, precision=precision).validate()
    if mac_operations < 0:
        raise EnergyEstimationError("mac_operations must be non-negative")

    scale = resolved.scale
    compute_pj = mac_operations * resolved.mac_pj * scale
    memory_mj = _estimate_memory_energy_mj(resolved, parameter_bytes, spike_events=0)
    compute_mj = compute_pj * _PJ_TO_MJ
    return EnergyEstimate(
        model=model_name,
        kind="ann",
        profile=resolved.name,
        compute_mj=compute_mj,
        memory_mj=memory_mj,
        communication_mj=0.0,
        total_mj=compute_mj + memory_mj,
        operations={"mac": float(mac_operations)},
        precision=resolved.precision,
    )


def estimate_snn_energy(
    model_name: str,
    *,
    synaptic_operations: int,
    neuron_updates: int,
    parameter_bytes: int = 0,
    profile: str | EnergyProfile | Mapping[str, Any] = "lif_cpu_reference",
    precision: str | None = None,
) -> EnergyEstimate:
    """Estimate SNN inference energy from synaptic events and neuron updates."""
    resolved = resolve_profile(profile)
    if precision:
        resolved = dataclasses.replace(resolved, precision=precision).validate()
    if synaptic_operations < 0 or neuron_updates < 0:
        raise EnergyEstimationError("operation counts must be non-negative")

    scale = resolved.scale
    synaptic_pj = synaptic_operations * resolved.synaptic_event_pj * scale
    neuron_pj = neuron_updates * resolved.neuron_update_pj * scale
    compute_mj = (synaptic_pj + neuron_pj) * _PJ_TO_MJ
    memory_mj = _estimate_memory_energy_mj(
        resolved, parameter_bytes, spike_events=synaptic_operations
    )
    return EnergyEstimate(
        model=model_name,
        kind="snn",
        profile=resolved.name,
        compute_mj=compute_mj,
        memory_mj=memory_mj,
        communication_mj=0.0,
        total_mj=compute_mj + memory_mj,
        operations={
            "synaptic_events": float(synaptic_operations),
            "neuron_updates": float(neuron_updates),
        },
        precision=resolved.precision,
    )


def estimate_energy(
    model_name: str,
    *,
    kind: str,
    profile: str | EnergyProfile | Mapping[str, Any] = "lif_cpu_reference",
    precision: str | None = None,
    parameter_bytes: int = 0,
    mac_operations: int = 0,
    synaptic_operations: int = 0,
    neuron_updates: int = 0,
) -> EnergyEstimate:
    """Dispatch to the ANN or SNN estimator based on ``kind``."""
    kind = kind.lower()
    if kind == "ann":
        return estimate_ann_energy(
            model_name,
            mac_operations=mac_operations,
            parameter_bytes=parameter_bytes,
            profile=profile,
            precision=precision,
        )
    if kind == "snn":
        return estimate_snn_energy(
            model_name,
            synaptic_operations=synaptic_operations,
            neuron_updates=neuron_updates,
            parameter_bytes=parameter_bytes,
            profile=profile,
            precision=precision,
        )
    raise EnergyEstimationError(f"Unknown model kind {kind!r}; expected 'ann' or 'snn'")


__all__ = [
    "DISCLAIMER",
    "EnergyEstimate",
    "estimate_ann_energy",
    "estimate_energy",
    "estimate_snn_energy",
    "resolve_profile",
]
