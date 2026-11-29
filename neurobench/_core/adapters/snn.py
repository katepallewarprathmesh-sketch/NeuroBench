"""Adapter for spiking neural networks executed over discrete timesteps."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from neurobench._core.adapters._torch_utils import (
    is_torch_module,
    model_dtype,
    model_size_bytes,
    module_count,
    module_device,
    neuron_state_bytes,
    parameter_count,
    primary_dtype,
)
from neurobench._core.adapters.base import AdapterMetadata, InferenceOutput, ModelAdapter
from neurobench._core.exceptions import AdapterError

#: Keys a spiking module may use to expose accumulated spikes.
_SPIKE_ATTRS = ("spike_record", "spikes", "recorded_spikes", "spike_trace")
#: Keys a spiking module may use to expose per-timestep membrane potentials.
#: ``membrane`` is the plainest name and the one the reference models use, so it
#: is checked first.
_MEMBRANE_ATTRS = (
    "membrane",
    "membrane_record",
    "membrane_potential",
    "potential",
    "v_mem",
)


@dataclasses.dataclass
class SNNExecutionPlan:
    """Describes how the adapter drives one spiking model.

    Attributes
    ----------
    timesteps:
        Number of simulation steps per inference.
    decode:
        How the per-timestep step outputs become class scores:

        * ``"rate"`` — sum the output spike frames and compare counts
          (the classic rate code; integer-valued),
        * ``"last"`` — the final step's returned tensor,
        * ``"sum"`` — same as ``"rate"`` for spike frames,
        * ``"membrane"`` — the final membrane potential recorded on the module
          (see ``_MEMBRANE_ATTRS``). Use this for models trained with a
          membrane readout: a spike count is integer-valued, so argmax over
          counts discards the sub-threshold evidence the network learned.
    """

    timesteps: int = 25
    decode: str = "rate"


class SNNAdapter(ModelAdapter):
    """Wrap a spiking network so it can be driven timestep by timestep.

    Supported spiking models fall into three categories:

    1. **Stateful modules** exposing a ``step(input)`` or ``forward_step``
       method that processes one timestep and returns logits. The adapter calls
       ``reset_state`` between samples and collects spikes from any of the
       conventional recording attributes.
    2. **Recorded-spike modules** that return ``(logits, spikes)`` from a single
       call and expose ``T`` (timesteps) as an attribute.
    3. **Output-spiking modules** whose forward pass returns a spike raster of
       shape ``(timesteps, batch, classes)``; logits are the per-class spike
       counts and the raster is the recorded output activity.

    Any model can opt into explicit behaviour by supplying ``timesteps`` and
    ``decode`` at wrap time.
    """

    kind = "snn"

    def __init__(
        self,
        model: Any,
        *,
        name: str | None = None,
        timesteps: int | None = None,
        decode: str = "rate",
        device: Any = None,
    ) -> None:
        super().__init__(model, name=name)
        self.device = device if device is not None else module_device(model)
        declared = timesteps
        if declared is None:
            declared = getattr(model, "timesteps", None) or getattr(model, "T", None)
        self.plan = SNNExecutionPlan(
            timesteps=int(declared) if declared else 25,
            decode=str(getattr(model, "decode", decode)),
        )
        self.timesteps = self.plan.timesteps
        self._spike_buffer: list[np.ndarray] = []
        self.metadata = self.describe()

    # -------------------------------------------------------------- helpers
    @property
    def _step_fn(self):
        for attribute in ("step", "forward_step", "step_once"):
            candidate = getattr(self.model, attribute, None)
            if callable(candidate):
                return candidate
        return None

    @property
    def _is_stepwise(self) -> bool:
        return self._step_fn is not None

    def reset_state(self) -> None:
        super().reset_state()
        self._spike_buffer = []

    # --------------------------------------------------------------- inputs
    def prepare_inputs(self, inputs: Any) -> Any:
        """Convert raw inputs to a float tensor on the model device and dtype."""
        if is_torch_module(self.model):
            import torch

            tensor = inputs if isinstance(inputs, torch.Tensor) else torch.as_tensor(inputs)
            if tensor.dtype not in (torch.float32, torch.float64, torch.float16):
                tensor = tensor.float()
            target_dtype = model_dtype(self.model)
            if target_dtype is not None and tensor.is_floating_point():
                tensor = tensor.to(target_dtype)
            return self.to_device(tensor, self.device)
        return self.to_device(np.asarray(inputs, dtype=np.float32), self.device)

    # -------------------------------------------------------------- forward
    def infer(self, inputs: Any) -> InferenceOutput:
        """Execute the spiking simulation and collect spikes.

        The returned :class:`InferenceOutput` always carries ``logits`` of shape
        ``(batch, classes)`` and, when spikes could be recorded, a binary spike
        array of shape ``(timesteps, batch, neurons)``.
        """
        prepared = self.prepare_inputs(inputs)
        if self._is_stepwise:
            return self._run_stepwise(prepared)
        return self._run_monolithic(prepared)

    def _run_stepwise(self, prepared: Any) -> InferenceOutput:
        """Drive a stateful module one timestep at a time.

        The membrane state is reset before the first step: every ``infer`` call
        must describe one batch from an initial state, otherwise residual
        potentials leak in from the previous batch and results depend on batch
        order. Execution runs under ``torch.no_grad()`` when the model is a
        module, which is what keeps the timed path free of autograd overhead
        and matches the monolithic path.
        """
        step = self._step_fn
        membrane_outputs: list[np.ndarray] = []
        spike_frames: list[np.ndarray] = []

        self.reset_state()
        if is_torch_module(self.model):
            import torch

            context = torch.no_grad()
        else:
            context = _nullcontext()

        with context:
            for _ in range(self.plan.timesteps):
                try:
                    raw = step(prepared)
                except Exception as exc:  # pragma: no cover - defensive
                    raise AdapterError(f"SNN step execution failed: {exc}") from exc

                logits, spikes = self._split_step_output(raw)
                if logits is not None:
                    membrane_outputs.append(logits)
                if spikes is not None:
                    spike_frames.append(spikes)

        if not spike_frames:
            spike_frames = self._collect_recorded_spikes()
        if not membrane_outputs and not spike_frames:
            raise AdapterError(
                "SNN step function returned no logits and recorded no spikes; "
                "expose a 'step(input)' method or a recording attribute."
            )

        recorded_membrane = (
            self._collect_membrane() if self.plan.decode == "membrane" else None
        )
        if recorded_membrane is not None:
            logits = recorded_membrane
        elif self.plan.decode == "last" and membrane_outputs:
            logits = membrane_outputs[-1]
        elif spike_frames and self.plan.decode in {"rate", "sum"}:
            logits = np.sum(np.stack(spike_frames, axis=0), axis=0)
        elif membrane_outputs:
            logits = membrane_outputs[-1]
        else:  # pragma: no cover - covered above
            logits = np.stack(spike_frames, axis=0).sum(axis=0)

        stack = np.stack(spike_frames, axis=0) if spike_frames else None
        return InferenceOutput(
            logits=logits,
            spikes=stack,
            timesteps=self.plan.timesteps,
            neuron_count=self._count_neurons(stack),
        )

    def _run_monolithic(self, prepared: Any) -> InferenceOutput:
        """Execute models that run their own internal time loop."""
        if is_torch_module(self.model):
            import torch

            context = torch.no_grad()
        else:
            context = _nullcontext()

        with context:
            try:
                raw = self.model(prepared)
            except Exception as exc:  # pragma: no cover - defensive
                raise AdapterError(f"SNN forward pass failed: {exc}") from exc

        logits, spikes = self._split_monolithic_output(raw)
        if spikes is None:
            spikes = self._collect_recorded_spikes()
        stack = self._stack_spikes(spikes)
        if logits is None and stack is not None:
            logits = stack.sum(axis=0)
        if logits is None:
            raise AdapterError("SNN forward pass did not yield logits or spikes.")

        timesteps = stack.shape[0] if stack is not None else self.plan.timesteps
        return InferenceOutput(
            logits=np.asarray(logits),
            spikes=stack,
            timesteps=int(timesteps),
            neuron_count=self._count_neurons(stack),
        )

    # -------------------------------------------------------------- parsing
    def _split_step_output(self, raw: Any):
        """Split a step function return into ``(logits, spikes)`` arrays."""
        if isinstance(raw, tuple) and len(raw) >= 2:
            return self._to_array_or_none(raw[0]), self._to_array_or_none(raw[1])
        array = self._to_array_or_none(raw)
        if array is None:
            return None, None
        if array.ndim == 3:  # (batch, neurons, ?) style spike tensor
            return None, array
        return array, None

    def _split_monolithic_output(self, raw: Any):
        """Split a monolithic forward return into ``(logits, spikes)``."""
        if isinstance(raw, (tuple, list)) and len(raw) == 2:
            return self._to_array_or_none(raw[0]), self._to_array_or_none(raw[1])
        array = self._to_array_or_none(raw)
        if array is None:
            return None, None
        if array.ndim == 3:
            # (timesteps, batch, classes) spike raster -> logits from counts.
            return array.sum(axis=0), array
        return array, None

    def _collect_membrane(self) -> np.ndarray | None:
        """Return the module's final readout membrane potential, if recorded.

        Checks ``_MEMBRANE_ATTRS`` on the module and its immediate submodules,
        so a network that records per-layer membrane state (the usual layout:
        ``model.lif2.membrane``) is found without the model having to expose a
        flattened copy. The last populated attribute wins, because the readout
        is the final spiking layer.
        """
        candidates = [self.model, *list(getattr(self.model, "children", lambda: [])())]
        found: list[np.ndarray] = []
        for module in candidates:
            for attribute in _MEMBRANE_ATTRS:
                value = getattr(module, attribute, None)
                array = self._to_array_or_none(value)
                if array is not None and array.ndim == 2:
                    found.append(array)
                    break
        if not found:
            return None
        # The readout is the *last* spiking layer: earlier membrane state (the
        # hidden layers) has a different width and is not a class score.
        return found[-1]

    def _collect_recorded_spikes(self) -> list[np.ndarray]:
        """Look for spike recording buffers on the wrapped module."""
        for attr in _SPIKE_ATTRS:
            recorded = getattr(self.model, attr, None)
            if recorded is None:
                continue
            array = self._to_array_or_none(recorded)
            if array is None:
                continue
            if array.ndim == 2:  # (batch, neurons) accumulated over time
                return [array]
            if array.ndim == 3:  # (timesteps, batch, neurons)
                return [frame for frame in array]
        return []

    def _stack_spikes(self, spikes: Any) -> np.ndarray | None:
        if spikes is None:
            return None
        if isinstance(spikes, list):
            return np.stack(spikes, axis=0) if spikes else None
        array = np.asarray(spikes)
        if array.ndim == 2:
            return array[np.newaxis, ...]
        return array

    def _to_array_or_none(self, value: Any) -> np.ndarray | None:
        if value is None:
            return None
        try:
            return self.to_numpy(value)
        except Exception:  # pragma: no cover - exotic output
            return None

    @staticmethod
    def _count_neurons(spikes: np.ndarray | None) -> int:
        if spikes is None or spikes.ndim < 3:
            return 0
        return int(np.asarray(spikes).shape[-1])

    # ------------------------------------------------------------- metadata
    def describe(self) -> AdapterMetadata:
        neurons = self._estimated_neurons()
        recorded = self._recorded_source()
        return AdapterMetadata(
            name=self.name,
            kind=self.kind,
            framework="pytorch" if is_torch_module(self.model) else "callable",
            parameter_count=parameter_count(self.model),
            size_bytes=model_size_bytes(self.model),
            dtype=primary_dtype(self.model),
            state_bytes=neuron_state_bytes(self.model, neurons),
            extra={
                "timesteps": self.plan.timesteps,
                "decode": self.plan.decode,
                "neurons": neurons,
                "recording_source": recorded,
                "submodules": module_count(self.model),
                "device": str(self.device) if self.device is not None else "cpu",
            },
        )

    def _estimated_neurons(self) -> int:
        """Best-effort neuron count from the final spiking layer."""
        modules = getattr(self.model, "modules", None)
        if not callable(modules):  # pragma: no cover - callable SNN
            return int(getattr(self.model, "neurons", 0) or 0)
        total = 0
        for module in modules():
            size = getattr(module, "num_neurons", None) or getattr(module, "features", None)
            if isinstance(size, int):
                total = max(total, size)
            out_features = getattr(module, "out_features", None)
            if isinstance(out_features, int):
                total = max(total, out_features)
        declared = getattr(self.model, "neurons", None)
        if isinstance(declared, int):
            total = max(total, declared)
        return int(total)

    def _recorded_source(self) -> str:
        if self._is_stepwise:
            return "step"
        for attr in _SPIKE_ATTRS:
            if getattr(self.model, attr, None) is not None:
                return attr
        return "forward_return"


class _nullcontext:
    """Minimal ``contextlib.nullcontext`` replacement for older interpreters."""

    def __enter__(self):
        return None

    def __exit__(self, *exc_info):  # pragma: no cover - trivial
        return False
