"""Operation counting for energy estimation.

The energy estimator needs operation counts, not wall-clock time. This module
counts dense multiply-accumulate (MAC) operations with forward hooks so that
nothing is hard-coded per architecture, and derives a synaptic fan-out estimate
for spiking networks from the layer widths.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from neurobench._core.adapters._torch_utils import TORCH_AVAILABLE, is_torch_module
from neurobench._core.exceptions import MetricError


class _MACCounter:
    """Forward-hook accumulator for Linear and Conv2d layers."""

    def __init__(self) -> None:
        self.macs: int = 0
        self.handles: list[Any] = []

    def attach(self, model: Any) -> None:
        import torch

        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                self.handles.append(module.register_forward_hook(self._linear_hook))
            elif isinstance(module, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d)):
                self.handles.append(module.register_forward_hook(self._conv_hook))

    def detach(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    # ------------------------------------------------------------- hooks
    def _linear_hook(self, module, inputs, outputs) -> None:
        batch = int(outputs.shape[0]) if outputs.dim() > 1 else 1
        self.macs += batch * int(module.in_features) * int(module.out_features)

    def _conv_hook(self, module, inputs, outputs) -> None:
        batch = int(outputs.shape[0])
        out_spatial = int(np.prod(outputs.shape[2:])) if outputs.dim() > 2 else 1
        kernel = int(np.prod(module.kernel_size))
        in_per_group = int(module.in_channels // module.groups)
        self.macs += batch * int(module.out_channels) * out_spatial * in_per_group * kernel


def count_macs(model: Any, sample_inputs: Any) -> int:
    """Count dense MAC operations for one forward pass of ``model``.

    Returns ``0`` for non-torch models, where operation counting is not
    observable without instrumentation. The count covers ``Linear`` and
    convolutional layers; activation functions, normalisation and pooling are
    excluded and documented as such in the report.
    """
    if not TORCH_AVAILABLE or not is_torch_module(model):
        return 0
    import torch

    counter = _MACCounter()
    counter.attach(model)
    try:
        with torch.no_grad():
            model(sample_inputs)
    except Exception as exc:  # pragma: no cover - defensive
        raise MetricError(f"Failed to count MAC operations: {exc}") from exc
    finally:
        counter.detach()
    return int(counter.macs)


def estimate_fanout(model: Any) -> int:
    """Estimate post-synaptic fan-out per spiking neuron.

    Uses the median width of linear layers as a proxy for the number of
    post-synaptic targets reached by a spike. Models without linear layers fall
    back to a fan-out of one, which reduces synaptic operations to the raw spike
    count.
    """
    if not TORCH_AVAILABLE or not is_torch_module(model):
        return 0
    import torch

    widths = [
        int(module.out_features)
        for module in model.modules()
        if isinstance(module, torch.nn.Linear)
    ]
    if not widths:
        return 1
    return int(np.median(widths))


def dense_layer_operations(parameter_count: int) -> int:
    """Rough MAC estimate from parameter count (2 parameters per connection)."""
    if parameter_count <= 0:
        return 0
    return int(parameter_count / 2)


__all__ = ["count_macs", "dense_layer_operations", "estimate_fanout"]
