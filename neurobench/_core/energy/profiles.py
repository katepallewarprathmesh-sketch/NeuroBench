"""Configurable computational cost profiles for energy estimation.

Every profile is a *model-based* estimate expressed in picojoules (pJ). It is
derived from published operation-count energy figures and from the numerical
precision assumed by the user. It is **not** a measurement of processor power.

Sources for the reference constants (all per operation, 45 nm CMOS class):

* Horowitz, "Computing's Energy Problem (and what we can do about it)", ISSCC 2014
  — 32-bit float add 0.9 pJ, 32-bit float multiply 3.7 pJ, 32-bit int add 0.1 pJ,
  32-bit SRAM read 5 pJ, 32-bit DRAM read 640 pJ.
* Merolla et al., "A million spiking-neuron integrated circuit with a scalable
  communication network and interface", Science 2014 — synaptic event ~1 pJ
  and neuron update ~10 pJ on the TrueNorth architecture.

The precision scaling below approximates how arithmetic and memory costs shrink
when moving from 32-bit to lower precision representations.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Mapping

from neurobench._core.exceptions import ConfigurationError

#: Supported numeric precisions and their relative cost multipliers.
PRECISION_SCALE: dict[str, float] = {
    "float64": 2.0,
    "float32": 1.0,
    "float16": 0.30,
    "bfloat16": 0.30,
    "int8": 0.12,
    "uint8": 0.12,
}


@dataclasses.dataclass(frozen=True)
class EnergyProfile:
    """Assumed per-operation energy costs, in picojoules.

    Attributes
    ----------
    name:
        Registry key.
    description:
        Human readable explanation shown in reports.
    precision:
        Numerical precision the costs refer to before scaling.
    mac_pj:
        Multiply-accumulate cost for dense ANN layers.
    ac_pj:
        Accumulate-only cost (used for spiking fan-in).
    synaptic_event_pj:
        Cost of one synaptic event delivered by a spike.
    neuron_update_pj:
        Cost of updating one neuron's state for one timestep.
    sram_access_pj:
        On-chip memory access cost.
    dram_access_pj:
        Off-chip memory access cost.
    """

    name: str
    description: str
    precision: str = "float32"
    mac_pj: float = 4.6
    ac_pj: float = 0.9
    synaptic_event_pj: float = 1.0
    neuron_update_pj: float = 10.0
    sram_access_pj: float = 5.0
    dram_access_pj: float = 640.0

    # ------------------------------------------------------------- helpers
    @property
    def scale(self) -> float:
        """Precision-dependent multiplier applied to arithmetic costs."""
        return PRECISION_SCALE.get(self.precision, 1.0)

    def scaled(self, values: Mapping[str, float]) -> dict[str, float]:
        """Scale the supplied cost values by the profile precision."""
        return {key: float(value) * self.scale for key, value in values.items()}

    def to_dict(self) -> dict[str, Any]:
        data = dataclasses.asdict(self)
        data["precision_scale"] = self.scale
        data["units"] = "pJ"
        data["disclaimer"] = (
            "Model-based estimate from configurable operation counts; "
            "not a measured processor energy figure."
        )
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EnergyProfile":
        known = {field.name for field in dataclasses.fields(cls)}
        payload = {k: v for k, v in data.items() if k in known}
        if "precision" in payload and payload["precision"] not in PRECISION_SCALE:
            raise ConfigurationError(
                f"Unsupported precision {payload['precision']!r}; "
                f"choose from {sorted(PRECISION_SCALE)}"
            )
        return cls(**payload)

    def validate(self) -> "EnergyProfile":
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if field.name in {"name", "description", "precision"}:
                continue
            if float(value) < 0:
                raise ConfigurationError(f"{field.name} must be non-negative")
        if self.precision not in PRECISION_SCALE:
            raise ConfigurationError(
                f"Unsupported precision {self.precision!r}; choose from {sorted(PRECISION_SCALE)}"
            )
        return self


#: Dense ANN reference profile: float32 multiply-accumulate dominated.
ANN_FLOAT32 = EnergyProfile(
    name="ann_float32",
    description="Dense ANN in float32; cost dominated by multiply-accumulate operations.",
    precision="float32",
    mac_pj=4.6,
    ac_pj=0.9,
    synaptic_event_pj=1.0,
    neuron_update_pj=10.0,
)

#: Spiking reference profile: synaptic and neuron-update event costs.
LIF_CPU_REFERENCE = EnergyProfile(
    name="lif_cpu_reference",
    description=(
        "Spiking network reference costs: ~1 pJ per synaptic event and ~10 pJ per "
        "neuron update (TrueNorth-class constants)."
    ),
    precision="float32",
    mac_pj=4.6,
    ac_pj=0.9,
    synaptic_event_pj=1.0,
    neuron_update_pj=10.0,
)

#: Low-precision ANN profile for quantised inference studies.
ANN_INT8 = EnergyProfile(
    name="ann_int8",
    description="Quantised ANN in int8; arithmetic and memory costs scaled to 8-bit.",
    precision="int8",
    mac_pj=4.6,
    ac_pj=0.1,
    synaptic_event_pj=1.0,
    neuron_update_pj=10.0,
)


BUILTIN_PROFILES = {
    "ann_float32": lambda: ANN_FLOAT32,
    "lif_cpu_reference": lambda: LIF_CPU_REFERENCE,
    "ann_int8": lambda: ANN_INT8,
}


__all__ = [
    "BUILTIN_PROFILES",
    "LIF_CPU_REFERENCE",
    "ANN_FLOAT32",
    "ANN_INT8",
    "EnergyProfile",
    "PRECISION_SCALE",
]
