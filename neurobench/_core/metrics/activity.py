"""Spiking activity metrics.

Definitions follow the specification:

``S_total = sum_t sum_i S_i(t)``
    Total number of spike events across all neurons and timesteps.

``D_spike = S_total / (N * T)``
    Fraction of neuron-timestep positions containing a spike.

The module also reports per-neuron firing rates, neuron-update counts and a
synaptic-operation estimate derived from the layer fan-out of the spiking
population. All figures are computed from the recorded spike tensor produced by
the SNN adapter so the measurement boundary is always the adapter output.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Mapping

import numpy as np

from neurobench._core.exceptions import MetricError


def _as_spike_array(spikes: Any) -> np.ndarray:
    array = np.asarray(spikes)
    if array.size == 0:
        raise MetricError("spike tensor is empty")
    if array.ndim == 2:
        array = array[np.newaxis, ...]
    if array.ndim != 3:
        raise MetricError(
            f"spike tensor must have shape (timesteps, batch, neurons); got {array.shape}"
        )
    return array.astype(np.float64, copy=False)


def total_spikes(spikes: Any) -> float:
    """Total number of spike events summed over timesteps and neurons."""
    return float(_as_spike_array(spikes).sum())


def spike_density(spikes: Any) -> float:
    """Fraction of neuron-timestep positions that contain a spike."""
    array = _as_spike_array(spikes)
    timesteps, batch, neurons = array.shape
    denominator = timesteps * batch * neurons
    return float(array.sum() / denominator) if denominator else 0.0


def spikes_per_neuron(spikes: Any) -> float:
    """Mean number of spikes emitted by a single neuron across the whole batch."""
    array = _as_spike_array(spikes)
    per_neuron = array.sum(axis=(0, 1))
    return float(per_neuron.mean()) if per_neuron.size else 0.0


def firing_rate(spikes: Any, timestep: float | None = None) -> float:
    """Average firing rate of the population.

    Parameters
    ----------
    spikes:
        Spike tensor of shape ``(timesteps, batch, neurons)``.
    timestep:
        Duration of one simulation step in seconds. When omitted the rate is
        expressed as spikes per neuron per timestep (Hz-equivalent for a unit
        timestep), which keeps the number hardware-independent.
    """
    array = _as_spike_array(spikes)
    timesteps, batch, neurons = array.shape
    denominator = timesteps * batch * neurons
    if denominator == 0:
        return 0.0
    rate = float(array.sum() / denominator)
    if timestep:
        # spikes / neuron / timestep  ->  spikes / (neuron * timestep_seconds)
        span = timesteps * float(timestep)
        return float(array.sum() / (batch * neurons * span)) if span else 0.0
    return rate


def neuron_updates(spikes_or_timesteps: Any, batch: int | None = None, neurons: int | None = None) -> int:
    """Neuron update count ``N * T * B`` for the recorded population.

    Accepts either a spike tensor or explicit ``timesteps``/``batch``/``neurons``
    arguments (``batch`` and ``neurons`` required in the latter case).
    """
    if isinstance(spikes_or_timesteps, (int, np.integer)) and batch is not None and neurons is not None:
        return int(spikes_or_timesteps) * int(batch) * int(neurons)
    array = _as_spike_array(spikes_or_timesteps)
    timesteps, batch_size, neuron_count = array.shape
    return int(timesteps * batch_size * neuron_count)


def synaptic_operations(spikes: Any, fan_out: int) -> int:
    """Estimated synaptic operations ``S_total * fan_out``.

    ``fan_out`` is the average number of post-synaptic targets per spiking
    neuron; pass the width of the layer receiving these spikes. Multiply the
    result by the synaptic energy cost in :mod:`.energy.estimator`.
    """
    if fan_out < 0:
        raise MetricError("fan_out must be non-negative")
    return int(round(total_spikes(spikes) * int(fan_out)))


def temporal_activity(spikes: Any) -> list[float]:
    """Total spikes recorded at each timestep (useful for activity plots)."""
    array = _as_spike_array(spikes)
    return [float(value) for value in array.sum(axis=(1, 2))]


@dataclasses.dataclass
class ActivityMetrics:
    """Bundle of SNN activity figures for one model."""

    total_spikes: float
    spikes_per_neuron: float
    firing_rate: float
    spike_density: float
    neuron_updates: int
    synaptic_operations: int
    timesteps: int
    neurons: int
    batch_size: int
    per_timestep: list[float] = dataclasses.field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def compute_activity_metrics(
    spikes: Any,
    *,
    fan_out: int = 0,
    timestep: float | None = None,
    reported: "Mapping[str, Any] | None" = None,
) -> ActivityMetrics:
    """Compute the full activity bundle from a spike tensor.

    Parameters
    ----------
    spikes:
        Binary spike array ``(timesteps, batch, neurons)``.
    fan_out:
        Average post-synaptic fan-out used for the synaptic operation estimate.
        ``0`` disables the estimate (reported as zero).
    timestep:
        Optional simulation step duration in seconds for reporting Hz.
    reported:
        Authoritative counts supplied by the adapter, e.g.
        ``{"total_spikes": ..., "neuron_updates": ..., "synaptic_operations": ...}``.
        Models that account for every spiking layer (rather than a single
        recorded raster) override the raster-derived figures here, so activity
        is never silently under-reported. Derived rates and densities are
        recomputed from the authoritative spike count.
    """
    array = _as_spike_array(spikes)
    timesteps, batch, neurons = array.shape
    counts = reported or {}

    total = _reported_float(counts, "total_spikes", total_spikes(array))
    updates = _reported_int(counts, "neuron_updates", neuron_updates(array))
    # Synaptic operations follow the authoritative spike total: when the adapter
    # reports all-layer counts, the raster is only a partial view.
    if counts.get("synaptic_operations") is not None:
        syn_ops = int(counts["synaptic_operations"])
    elif counts.get("total_spikes") is not None:
        syn_ops = int(round(total * int(fan_out)))
    else:
        syn_ops = synaptic_operations(array, fan_out)

    # Rates and densities are tied to the authoritative total. Scaling the
    # raster preserves the (timesteps, batch, neurons) geometry while making
    # ``array.sum()`` equal ``total``, so the existing helpers stay the single
    # definition of each derived rate.
    scaled = _scaled_to_total(array, total)

    return ActivityMetrics(
        total_spikes=float(total),
        spikes_per_neuron=spikes_per_neuron(scaled),
        firing_rate=firing_rate(scaled, timestep=timestep),
        spike_density=spike_density(scaled),
        neuron_updates=int(updates),
        synaptic_operations=int(syn_ops),
        timesteps=int(timesteps),
        neurons=int(neurons),
        batch_size=int(batch),
        per_timestep=temporal_activity(array),
    )


def _scaled_to_total(array: np.ndarray, total: float) -> np.ndarray:
    """Rescale ``array`` so it sums to ``total`` while keeping its shape.

    Used only to feed the derived-rate helpers when an adapter reports
    authoritative counts that the recorded raster does not capture.
    """
    recorded = float(array.sum())
    if recorded <= 0.0:
        return array
    return array * (float(total) / recorded)


def _reported_float(values: "Mapping[str, Any]", key: str, default: float) -> float:
    raw = values.get(key)
    return float(raw) if raw is not None else float(default)


def _reported_int(values: "Mapping[str, Any]", key: str, default: int) -> int:
    raw = values.get(key)
    return int(raw) if raw is not None else int(default)


__all__ = [
    "ActivityMetrics",
    "compute_activity_metrics",
    "firing_rate",
    "neuron_updates",
    "spike_density",
    "spikes_per_neuron",
    "synaptic_operations",
    "temporal_activity",
    "total_spikes",
]
