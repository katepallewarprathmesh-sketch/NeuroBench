"""Energy estimation from configurable computational cost models."""

from __future__ import annotations

from neurobench._core.energy.estimator import (
    DISCLAIMER,
    EnergyEstimate,
    estimate_ann_energy,
    estimate_energy,
    estimate_snn_energy,
    resolve_profile,
)
from neurobench._core.energy.profiles import (
    ANN_FLOAT32,
    ANN_INT8,
    BUILTIN_PROFILES,
    LIF_CPU_REFERENCE,
    PRECISION_SCALE,
    EnergyProfile,
)

__all__ = [
    "ANN_FLOAT32",
    "ANN_INT8",
    "BUILTIN_PROFILES",
    "DISCLAIMER",
    "EnergyEstimate",
    "EnergyProfile",
    "LIF_CPU_REFERENCE",
    "PRECISION_SCALE",
    "estimate_ann_energy",
    "estimate_energy",
    "estimate_snn_energy",
    "resolve_profile",
]
