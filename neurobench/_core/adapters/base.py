"""Common model adapter interface.

Every adapter answers the same questions for the benchmark engine:

* How do I prepare raw evaluation inputs?
* How do I execute one forward pass and collect spikes (when applicable)?
* How do I decode logits into class predictions?
* What metadata describes the model I am benchmarking?

Keeping those responsibilities behind one interface means the execution engine,
metric suite and energy estimator never branch on model type.
"""

from __future__ import annotations

import abc
import dataclasses
from typing import Any, Mapping, Sequence

import numpy as np


@dataclasses.dataclass
class AdapterMetadata:
    """Static description of a wrapped model.

    Attributes
    ----------
    name:
        Human readable model name.
    kind:
        ``"ann"`` or ``"snn"``.
    framework:
        Originating framework, currently ``"pytorch"`` or ``"callable"``.
    parameter_count:
        Number of trainable parameters (0 when unavailable).
    size_bytes:
        Storage size of the parameters in bytes.
    dtype:
        Nominal numerical precision, e.g. ``"float32"``.
    state_bytes:
        Estimated runtime neuron state (membrane potentials and related
        buffers) held per evaluation sample, in bytes.
    extra:
        Free-form metadata supplied by the user (checkpoint hash, encoder, ...).
    """

    name: str
    kind: str
    framework: str = "pytorch"
    parameter_count: int = 0
    size_bytes: int = 0
    dtype: str = "float32"
    state_bytes: int = 0
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class InferenceOutput:
    """Result of one adapter inference call.

    Attributes
    ----------
    logits:
        Model outputs of shape ``(batch, classes)`` as a NumPy array.
    spikes:
        Optional spike tensor of shape ``(timesteps, batch, neurons)`` holding
        binary events, or ``None`` for analog models.
    timesteps:
        Number of simulation steps executed (``1`` for ANN inference).
    neuron_count:
        Number of spiking neurons that produced ``spikes``.
    extra:
        Adapter specific measurements (e.g. per-layer spike counts). Keys
        ``total_spikes``, ``neuron_updates`` and ``synaptic_operations`` are
        treated as authoritative activity figures when present: adapters for
        models that count across *all* layers (not only the recorded raster)
        should set them so the framework does not under-report activity.
    """

    logits: np.ndarray
    spikes: np.ndarray | None = None
    timesteps: int = 1
    neuron_count: int = 0
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)


class ModelAdapter(abc.ABC):
    """Abstract base class implemented by every model adapter."""

    kind: str = "generic"

    #: Set by :meth:`__init__`; adapters must call ``super().__init__``.
    metadata: AdapterMetadata

    def __init__(self, model: Any, *, name: str | None = None) -> None:
        self.model = model
        self.name = name or type(model).__name__
        self.timesteps: int = 1

    # ----------------------------------------------------------- lifecycle
    def initialise(self) -> None:
        """Move the model into evaluation mode and freeze profiling state."""
        if hasattr(self.model, "eval"):
            self.model.eval()

    def reset_state(self) -> None:
        """Reset any runtime neuron state before a new evaluation sample."""
        for attr in ("reset", "reset_state", "reset_hidden"):
            reset = getattr(self.model, attr, None)
            if callable(reset):
                reset()
                return
        hidden = getattr(self.model, "hidden_state", None)
        if hidden is not None and callable(getattr(hidden, "zero_", None)):
            hidden.zero_()

    # --------------------------------------------------------- data plumbing
    @abc.abstractmethod
    def prepare_inputs(self, inputs: Any) -> Any:
        """Convert raw evaluation inputs into the format this model expects."""

    @abc.abstractmethod
    def infer(self, inputs: Any) -> InferenceOutput:
        """Execute one inference pass and return logits plus optional spikes."""

    # -------------------------------------------------------------- decoding
    def decode(self, output: InferenceOutput) -> np.ndarray:
        """Decode logits into integer class predictions.

        Supports multi-class (``argmax``), multi-label (``> 0``) and
        single-output regression-style outputs.
        """
        logits = np.asarray(output.logits)
        if logits.ndim < 2:
            logits = logits.reshape(1, -1)
        classes = logits.shape[-1]
        if classes == 1:
            return (logits.reshape(-1) > 0.0).astype(np.int64)
        return logits.argmax(axis=-1).astype(np.int64)

    # ------------------------------------------------------------- metadata
    @abc.abstractmethod
    def describe(self) -> AdapterMetadata:
        """Return static model metadata used for reporting and estimation."""

    # -------------------------------------------------------------- helpers
    @staticmethod
    def to_numpy(value: Any) -> np.ndarray:
        """Convert tensors or sequences to a contiguous NumPy array."""
        if isinstance(value, np.ndarray):
            return value
        detached = getattr(value, "detach", None)
        if callable(detached):
            value = detached()
        cpu = getattr(value, "cpu", None)
        if callable(cpu):
            value = cpu()
        numpy_fn = getattr(value, "numpy", None)
        if callable(numpy_fn):
            return np.asarray(numpy_fn())
        return np.asarray(value)

    @staticmethod
    def to_device(value: Any, device: Any) -> Any:
        """Best-effort move of a tensor or container of tensors onto ``device``."""
        if device is None:
            return value
        move = getattr(value, "to", None)
        if callable(move):
            return move(device)
        if isinstance(value, Mapping):
            return {k: ModelAdapter.to_device(v, device) for k, v in value.items()}
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return type(value)(ModelAdapter.to_device(v, device) for v in value)
        return value

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}(name={self.name!r}, kind={self.kind!r})"
