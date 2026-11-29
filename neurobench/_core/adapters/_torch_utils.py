"""Small helpers shared by the ANN and SNN adapters.

Torch is an optional runtime dependency of the adapter layer so that users can
benchmark plain NumPy callables without pulling the framework in. Everything
here degrades to ``None`` when torch is unavailable.
"""

from __future__ import annotations

from typing import Any

try:  # pragma: no cover - import guard
    import torch

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - torch missing
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


def is_torch_module(model: Any) -> bool:
    """Return ``True`` when ``model`` is a ``torch.nn.Module``."""
    if not TORCH_AVAILABLE:
        return False
    return isinstance(model, torch.nn.Module)


def dtype_name(dtype: Any) -> str:
    """Normalise a torch/numpy dtype into a readable precision string."""
    if dtype is None:
        return "float32"
    text = str(dtype).replace("torch.", "")
    aliases = {
        "float": "float32",
        "double": "float64",
        "half": "float16",
        "bfloat16": "bfloat16",
        "int8": "int8",
        "uint8": "uint8",
        "qint8": "int8",
    }
    return aliases.get(text, text)


def dtype_bytes(dtype: Any) -> int:
    """Return the storage size of one element of ``dtype`` in bytes."""
    if dtype is None:
        return 4
    if TORCH_AVAILABLE and isinstance(dtype, torch.dtype):
        return torch.tensor([], dtype=dtype).element_size()
    try:
        import numpy as np

        return int(np.dtype(dtype).itemsize)
    except Exception:  # pragma: no cover - exotic dtype
        return 4


def model_parameters(model: Any):
    """Iterate over trainable parameters of a torch module (empty otherwise)."""
    if is_torch_module(model):
        return list(model.parameters())
    return []


def parameter_count(model: Any) -> int:
    """Count parameters, preferring ``numel`` when available."""
    total = 0
    for parameter in model_parameters(model):
        numel = getattr(parameter, "numel", None)
        if callable(numel):
            total += int(numel())
        else:  # pragma: no cover - numpy fallback
            total += int(getattr(parameter, "size", 0))
    return total


def model_size_bytes(model: Any) -> int:
    """Storage size of all parameters, in bytes."""
    total = 0
    for parameter in model_parameters(model):
        numel = getattr(parameter, "numel", None)
        dtype = getattr(parameter, "dtype", None)
        if callable(numel):
            total += int(numel()) * dtype_bytes(dtype)
    return total


def primary_dtype(model: Any) -> str:
    """Pick the dtype of the first parameter to report model precision."""
    for parameter in model_parameters(model):
        return dtype_name(getattr(parameter, "dtype", None))
    return "float32"


def module_device(model: Any) -> Any:
    """Return the device a module lives on, or ``None`` for plain callables."""
    if is_torch_module(model):
        for parameter in model_parameters(model):
            return getattr(parameter, "device", None)
    return None


def neuron_state_bytes(model: Any, neuron_count: int) -> int:
    """Estimate per-timestep neuron state memory for a spiking model.

    A leaky integrate-and-fire neuron holds one membrane potential and one
    previous-spike flag, so the default accounts for two values per neuron in
    the model's numerical precision.
    """
    if neuron_count <= 0:
        return 0
    return int(neuron_count * 2 * dtype_bytes(primary_dtype(model)))


def module_count(model: Any) -> int:
    """Count the submodules in a torch model (``1`` for plain callables)."""
    if is_torch_module(model):
        return sum(1 for _ in model.modules())
    return 1


def model_dtype(model: Any):
    """Return the dtype of the model's first parameter (``None`` for callables)."""
    for parameter in model_parameters(model):
        return getattr(parameter, "dtype", None)
    return None
