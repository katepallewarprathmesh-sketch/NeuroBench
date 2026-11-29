"""Factory helpers that turn user supplied models into adapters."""

from __future__ import annotations

from typing import Any

from neurobench._core.adapters._torch_utils import TORCH_AVAILABLE, is_torch_module
from neurobench._core.adapters.ann import ANNAdapter
from neurobench._core.adapters.base import ModelAdapter
from neurobench._core.adapters.snn import SNNAdapter
from neurobench._core.exceptions import AdapterError

#: Model attributes that indicate a spiking implementation.
_SNN_MARKERS = (
    "spike_fn",
    "surrogate_gradient",
    "membrane",
    "v_threshold",
    "spikes",
    "spike_record",
    "step",
    "forward_step",
    "timesteps",
    "num_steps",
    "T",
)


def looks_spiking(model: Any) -> bool:
    """Heuristically decide whether ``model`` is a spiking network.

    A model is treated as spiking when it advertises any conventional spiking
    attribute (surrogate gradient, membrane potential, spike recording buffer,
    timestep loop) or when its type name contains ``snn``/``spiking``.
    """
    type_name = type(model).__name__.lower()
    if "snn" in type_name or "spiking" in type_name or "lif" in type_name:
        return True
    return any(hasattr(model, marker) for marker in _SNN_MARKERS)


def auto_adapter(model: Any, *, name: str | None = None, **kwargs) -> ModelAdapter:
    """Wrap ``model`` with the most appropriate adapter.

    Parameters
    ----------
    model:
        A :class:`~neurobench._core.adapters.base.ModelAdapter` (returned
        unchanged), a ``torch.nn.Module``, or a callable.
    name:
        Optional display name recorded in results.
    **kwargs:
        Forwarded to the selected adapter constructor.

    Raises
    ------
    AdapterError
        If ``model`` is neither an adapter nor a callable.
    """
    if isinstance(model, ModelAdapter):
        if name and model.name != name:
            model.name = name
            model.metadata = model.describe()
        return model
    if not callable(model) and not is_torch_module(model):
        raise AdapterError(
            f"Cannot benchmark object of type {type(model).__name__}: "
            "expected a torch module, a callable or a ModelAdapter."
        )
    if looks_spiking(model):
        return SNNAdapter(model, name=name, **kwargs)
    return ANNAdapter(model, name=name, **kwargs)


def wrap(model: Any, *, name: str | None = None, kind: str | None = None, **kwargs) -> ModelAdapter:
    """Wrap ``model`` forcing a specific adapter ``kind`` (``"ann"``/``"snn"``)."""
    if kind is None:
        return auto_adapter(model, name=name, **kwargs)
    kind = kind.lower()
    if kind == "ann":
        return ANNAdapter(model, name=name, **kwargs)
    if kind == "snn":
        return SNNAdapter(model, name=name, **kwargs)
    raise AdapterError(f"Unknown adapter kind {kind!r}; expected 'ann' or 'snn'.")


__all__ = ["auto_adapter", "looks_spiking", "wrap", "TORCH_AVAILABLE"]
