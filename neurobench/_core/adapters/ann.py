"""Adapter for conventional, dense artificial neural networks."""

from __future__ import annotations

from typing import Any

import numpy as np

from neurobench._core.adapters._torch_utils import (
    dtype_bytes,
    is_torch_module,
    model_dtype,
    model_size_bytes,
    module_count,
    module_device,
    parameter_count,
    primary_dtype,
)
from neurobench._core.adapters.base import AdapterMetadata, InferenceOutput, ModelAdapter
from neurobench._core.exceptions import AdapterError


class ANNAdapter(ModelAdapter):
    """Wrap a dense ANN (``torch.nn.Module`` or callable) for benchmarking.

    The adapter normalises inputs to floating point tensors, executes a single
    dense forward pass, and reports parameter memory, precision and device
    metadata to the engine.
    """

    kind = "ann"

    def __init__(self, model: Any, *, name: str | None = None, device: Any = None) -> None:
        super().__init__(model, name=name)
        self.timesteps = 1
        self.device = device if device is not None else module_device(model)
        self.metadata = self.describe()

    # --------------------------------------------------------------- inputs
    def prepare_inputs(self, inputs: Any) -> Any:
        """Cast inputs to the model's parameter dtype and device.

        Reduced-precision models (float16/bfloat16) receive matching inputs so a
        precision study does not silently feed float32 activations into half
        weights.
        """
        if is_torch_module(self.model):
            import torch

            tensor = inputs if isinstance(inputs, torch.Tensor) else torch.as_tensor(inputs)
            if tensor.dtype not in (torch.float32, torch.float64, torch.float16):
                tensor = tensor.float()
            target_dtype = model_dtype(self.model)
            if target_dtype is not None and tensor.is_floating_point():
                tensor = tensor.to(target_dtype)
            return self.to_device(tensor, self.device)
        array = np.asarray(inputs, dtype=np.float32)
        return self.to_device(array, self.device)

    # -------------------------------------------------------------- forward
    def infer(self, inputs: Any) -> InferenceOutput:
        """Run one forward pass under ``no_grad`` and detach the logits."""
        prepared = inputs if self._looks_prepared(inputs) else self.prepare_inputs(inputs)
        if is_torch_module(self.model):
            import torch

            with torch.no_grad():
                try:
                    output = self.model(prepared)
                except Exception as exc:  # pragma: no cover - defensive
                    raise AdapterError(f"ANN forward pass failed: {exc}") from exc
        else:
            try:
                output = self.model(prepared)
            except Exception as exc:  # pragma: no cover - defensive
                raise AdapterError(f"ANN callable failed: {exc}") from exc

        logits = self.to_numpy(output)
        if logits.ndim == 1:
            logits = logits.reshape(1, -1)
        return InferenceOutput(logits=logits, timesteps=1, neuron_count=0)

    def _looks_prepared(self, value: Any) -> bool:
        """Heuristic: skip re-preparation when the engine already converted."""
        if is_torch_module(self.model):
            try:
                import torch

                return isinstance(value, torch.Tensor)
            except Exception:  # pragma: no cover
                return False
        return isinstance(value, np.ndarray)

    # ------------------------------------------------------------- metadata
    def describe(self) -> AdapterMetadata:
        neurons = self._infer_output_units()
        return AdapterMetadata(
            name=self.name,
            kind=self.kind,
            framework="pytorch" if is_torch_module(self.model) else "callable",
            parameter_count=parameter_count(self.model),
            size_bytes=model_size_bytes(self.model),
            dtype=primary_dtype(self.model),
            state_bytes=neurons * dtype_bytes(primary_dtype(self.model)),
            extra={
                "submodules": module_count(self.model),
                "device": str(self.device) if self.device is not None else "cpu",
            },
        )

    def _infer_output_units(self) -> int:
        """Return the size of the final linear layer when one is discoverable."""
        modules = getattr(self.model, "modules", None)
        if not callable(modules):  # pragma: no cover - plain callable
            return 0
        for module in reversed(list(modules())):
            out_features = getattr(module, "out_features", None)
            if isinstance(out_features, int):
                return out_features
        return 0
