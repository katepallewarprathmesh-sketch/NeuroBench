"""Memory accounting for models and inference runs.

Three quantities are deliberately separated because they answer different
questions:

* **parameter memory** — bytes occupied by trainable weights,
* **runtime state memory** — neuron state held between timesteps (SNNs mostly),
* **peak process memory** — the OS-level high-water mark observed during the
  timed inference window (best-effort, includes allocator overhead).

Checkpoint file size is *not* treated as equivalent to inference memory.
"""

from __future__ import annotations

import dataclasses
import os
import resource
import sys
from typing import Any, Mapping

import numpy as np

from neurobench._core.adapters._torch_utils import (
    TORCH_AVAILABLE,
    dtype_bytes,
    is_torch_module,
)

try:  # pragma: no cover - platform dependent
    import psutil
except Exception:  # pragma: no cover - psutil optional
    psutil = None  # type: ignore[assignment]


@dataclasses.dataclass
class MemoryMeasurement:
    """Memory figures gathered for one model."""

    parameter_bytes: int
    state_bytes: int
    peak_process_bytes: int | None
    peak_accelerator_bytes: int | None
    activation_bytes: int | None = None

    @property
    def total_bytes(self) -> int:
        """Parameter plus runtime state, the directly comparable model footprint."""
        return int(self.parameter_bytes + self.state_bytes)

    def as_dict(self) -> dict[str, Any]:
        return {
            "parameter_bytes": int(self.parameter_bytes),
            "state_bytes": int(self.state_bytes),
            "activation_bytes": self.activation_bytes,
            "total_bytes": self.total_bytes,
            "parameter_mb": round(self.parameter_bytes / 2**20, 6),
            "state_mb": round(self.state_bytes / 2**20, 6),
            "peak_process_bytes": self.peak_process_bytes,
            "peak_process_mb": (
                round(self.peak_process_bytes / 2**20, 6)
                if self.peak_process_bytes is not None
                else None
            ),
            "peak_accelerator_bytes": self.peak_accelerator_bytes,
            "peak_accelerator_mb": (
                round(self.peak_accelerator_bytes / 2**20, 6)
                if self.peak_accelerator_bytes is not None
                else None
            ),
        }


def process_rss_bytes() -> int | None:
    """Current resident set size of the process, when observable."""
    if psutil is not None:
        return int(psutil.Process(os.getpid()).memory_info().rss)
    try:  # pragma: no cover - fallback for Linux without psutil
        with open("/proc/self/statm", "r", encoding="utf-8") as handle:
            pages = int(handle.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except Exception:  # pragma: no cover
        return None


def peak_process_bytes() -> int | None:
    """High-water mark of process RSS in bytes (Linux/macOS ``ru_maxrss``)."""
    try:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        peak = usage.ru_maxrss
        # Linux reports KiB, macOS reports bytes.
        if sys.platform != "darwin":
            peak *= 1024
        return int(peak)
    except Exception:  # pragma: no cover - unsupported platform
        if psutil is not None:
            info = psutil.Process(os.getpid()).memory_info()
            return int(getattr(info, "peak_wset", info.rss))
        return None


def reset_peak_process_memory() -> None:
    """Reset the peak RSS counter where the platform supports it.

    Linux kernels only expose a resettable high-water mark through
    ``/proc/self/clear_refs``; failures are silently ignored because this is a
    best-effort diagnostic.
    """
    path = "/proc/self/clear_refs"
    try:  # pragma: no cover - Linux specific
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("5")
    except Exception:
        pass


def accelerator_allocated_bytes() -> int | None:
    """Bytes currently allocated on the default CUDA device, if any."""
    if not TORCH_AVAILABLE:  # pragma: no cover
        return None
    try:
        import torch

        if torch.cuda.is_available():  # pragma: no cover - requires GPU
            return int(torch.cuda.memory_allocated())
    except Exception:  # pragma: no cover
        return None
    return None


def accelerator_peak_bytes() -> int | None:
    """Peak bytes allocated on the default CUDA device, if any."""
    if not TORCH_AVAILABLE:  # pragma: no cover
        return None
    try:
        import torch

        if torch.cuda.is_available():  # pragma: no cover - requires GPU
            return int(torch.cuda.max_memory_allocated())
    except Exception:  # pragma: no cover
        return None
    return None


def parameter_bytes(model: Any) -> int:
    """Bytes held by model parameters."""
    total = 0
    for parameter in _parameters(model):
        numel = getattr(parameter, "numel", None)
        if callable(numel):
            total += int(numel()) * dtype_bytes(getattr(parameter, "dtype", None))
    return total


def _parameters(model: Any):
    if is_torch_module(model):
        return list(model.parameters())
    return []


def activation_bytes_from_shapes(
    shapes: list[tuple[int, ...]], dtype: Any = "float32"
) -> int:
    """Bytes needed to hold activation tensors with the given shapes."""
    item = dtype_bytes(dtype)
    return int(sum(int(np.prod(shape)) for shape in shapes) * item)


def estimate_state_bytes(
    metadata: Mapping[str, Any] | Any,
    neuron_count: int | None = None,
) -> int:
    """Estimate runtime state memory from adapter metadata.

    Prefers the adapter-provided ``state_bytes`` figure and falls back to
    ``2 values per neuron`` (membrane potential + previous spike) in the model
    precision.
    """
    if hasattr(metadata, "state_bytes"):
        return int(getattr(metadata, "state_bytes") or 0)
    extra = dict(metadata.get("extra", {}) if isinstance(metadata, Mapping) else {})
    neurons = neuron_count if neuron_count is not None else extra.get("neurons", 0)
    dtype = metadata.get("dtype", "float32") if isinstance(metadata, Mapping) else "float32"
    return int((neurons or 0) * 2 * dtype_bytes(dtype))


def measure_memory(
    model: Any | None = None,
    *,
    state_bytes: int = 0,
    activation_bytes: int | None = None,
    include_process_peak: bool = True,
) -> MemoryMeasurement:
    """Collect a :class:`MemoryMeasurement` for ``model``.

    Parameters
    ----------
    model:
        Torch module to size parameters for, or ``None`` when sizing an
        already-described adapter.
    state_bytes:
        Runtime neuron state bytes (from adapter metadata).
    activation_bytes:
        Optional intermediate activation estimate.
    include_process_peak:
        Whether to read the OS high-water mark (cheap, but global to the process).
    """
    return MemoryMeasurement(
        parameter_bytes=parameter_bytes(model) if model is not None else 0,
        state_bytes=int(state_bytes),
        peak_process_bytes=peak_process_bytes() if include_process_peak else None,
        peak_accelerator_bytes=accelerator_peak_bytes(),
        activation_bytes=activation_bytes,
    )


__all__ = [
    "MemoryMeasurement",
    "accelerator_allocated_bytes",
    "accelerator_peak_bytes",
    "activation_bytes_from_shapes",
    "estimate_state_bytes",
    "measure_memory",
    "parameter_bytes",
    "peak_process_bytes",
    "process_rss_bytes",
    "reset_peak_process_memory",
]
