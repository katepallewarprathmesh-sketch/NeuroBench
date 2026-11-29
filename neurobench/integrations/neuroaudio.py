"""NeuroAudio integration: benchmark its ANN/SNN classifiers with NeuroBench.

What this bridge solves
-----------------------
NeuroAudio evaluates audio classifiers on pre-extracted log-Mel features with an
encoder that turns features into spike trains:

* ``ANNModel``  — plain dense baseline, consumes ``(B, F)`` features,
* ``SNNModel``  — spiking classifier, consumes encoded ``(B, T, F)`` spikes and
  can return ``SNNOutput`` (logits + ``(T, B, C)`` readout spike counts).

NeuroBench's generic adapters cannot wrap ``SNNModel`` directly: its ``forward``
needs encoder output rather than raw inputs, and its activity is only exposed
when ``return_output=True``. :class:`NeuroAudioSNNAdapter` performs the encoder
call inside ``infer`` so the measured latency boundary matches what NeuroAudio
itself reports (encoder + network), and records exactly the spike tensor
NeuroAudio produced — no re-derivation, no double counting.

Encoder-only comparison (the Phase 11 question "how do spike encoders change
computational activity?") is available through
:class:`SpikeEncoderAdapter`, which benchmarks the cost and sparsity of an
encoder as a model in its own right.

Example
-------
>>> from neurobench.integrations.neuroaudio import build_neuroaudio_benchmark
>>> benchmark = build_neuroaudio_benchmark(
...     ann=ann_model, snn=snn_model, encoder=encoder,
...     features=test_features, labels=test_labels,
... )
>>> results = benchmark.run()
"""

from __future__ import annotations

from typing import Any

import numpy as np

from neurobench._core.adapters.base import AdapterMetadata, InferenceOutput, ModelAdapter
from neurobench._core.exceptions import AdapterError, ConfigurationError
from neurobench.integrations._deps import import_sibling

#: Default dataset descriptor recorded in results for NeuroAudio runs.
NEUROAUDIO_DATASET = "ESC-50 (pre-extracted log-Mel features)"


class NeuroAudioSNNAdapter(ModelAdapter):
    """Drive a NeuroAudio ``SNNModel`` from raw features through its encoder.

    Parameters
    ----------
    model:
        A ``neuroaudio._core.models.snn.SNNModel`` instance.
    encoder:
        Fitted ``neuroaudio`` spike encoder exposing ``encode(features)``.
    name:
        Display name recorded in results.
    timesteps:
        Simulation steps used for replay-style stepping of the encoder output.
        ``None`` uses the encoder's own ``steps`` attribute.
    decode:
        ``"rate"`` (class evidence is the readout spike count, matching
        NeuroAudio's decoder) or ``"logits"`` (use ``SNNModel``'s mixed logits).
    include_encoder_in_latency:
        When ``True`` (default) ``infer`` times/encodes internally, so the
        latency boundary covers the full NeuroAudio per-sample path. When
        ``False`` the input is expected to be already encoded.
    include_membrane_raster:
        NeuroAudio's ``SNNOutput.spike_counts`` holds the graded readout
        *current*, not binary spikes. Set this to ``True`` only when a binary
        raster is needed for temporal-activity plots; it is derived by
        thresholding the transit and is not a hardware spike count. The
        authoritative activity figures come from ``SNNOutput.total_spikes`` and
        ``layer_spikes`` either way.
    """

    kind = "snn"

    def __init__(
        self,
        model: Any,
        encoder: Any | None = None,
        *,
        name: str | None = None,
        timesteps: int | None = None,
        decode: str = "rate",
        include_encoder_in_latency: bool = True,
        include_membrane_raster: bool = False,
        device: Any = None,
    ) -> None:
        if encoder is None and include_encoder_in_latency:
            raise ConfigurationError(
                "NeuroAudioSNNAdapter needs an encoder to map features to spikes "
                "(pass encoder=..., or set include_encoder_in_latency=False and "
                "supply already-encoded (B, T, F) inputs)."
            )
        super().__init__(model, name=name or type(model).__name__)
        self.encoder = encoder
        self.decode_mode = decode
        self.include_encoder_in_latency = include_encoder_in_latency
        self.include_membrane_raster = include_membrane_raster
        self.device = device
        declared = timesteps
        if declared is None and encoder is not None:
            declared = getattr(encoder, "steps", None)
        self.timesteps = int(declared or 0) or self._infer_timesteps(model)
        self._validate_encoder_geometry(model, encoder)
        self.metadata = self.describe()

    # --------------------------------------------------------------- inputs
    def prepare_inputs(self, inputs: Any) -> Any:
        """Pass raw features through unchanged; encoding happens in ``infer``."""
        if self.include_encoder_in_latency:
            return inputs
        return self.to_device(inputs, self.device)

    def _encode(self, features: Any) -> Any:
        """Run the NeuroAudio encoder on one batch of features."""
        if self.encoder is None:
            return features
        try:
            encoded = self.encoder.encode(np.asarray(features))
        except Exception as exc:  # pragma: no cover - defensive
            raise AdapterError(f"NeuroAudio encoder failed: {exc}") from exc
        return encoded

    # -------------------------------------------------------------- forward
    def infer(self, inputs: Any) -> InferenceOutput:
        """Encode (optionally) then run ``SNNModel`` with output collection.

        When ``include_encoder_in_latency`` is set, ``inputs`` are *always*
        treated as raw features and encoded here — including when the dataset
        happens to yield tensors — so the measured boundary is deterministic.
        """
        import torch

        if self.include_encoder_in_latency:
            encoded = self._encode(self.to_numpy(inputs))
            prepared = torch.as_tensor(np.asarray(encoded), dtype=torch.float32)
        else:
            prepared = torch.as_tensor(
                np.asarray(inputs) if not isinstance(inputs, torch.Tensor) else inputs,
                dtype=torch.float32,
            )
        prepared = self.to_device(prepared, self.device)

        with torch.no_grad():
            try:
                output = self.model(prepared, return_output=True)
            except Exception as exc:  # pragma: no cover - defensive
                raise AdapterError(f"NeuroAudio SNN forward pass failed: {exc}") from exc

        logits = self.to_numpy(getattr(output, "logits", output))
        timesteps = int(getattr(output, "timesteps", 0) or self.timesteps or 1)

        # Activity accounting.
        #
        # NeuroAudio reports ``total_spikes``/``neuron_updates`` over every
        # spiking layer, and ``layer_spikes`` per hidden layer. Those are
        # authoritative: count them directly.
        #
        # ``SNNOutput.spike_counts`` is NOT a spike train — despite the name it
        # holds the graded readout current (``out_spikes[step] = out_cur``),
        # with negative values. Treating it as binary spikes would corrupt the
        # activity metrics and energy estimate, so it is only converted when the
        # caller explicitly asks for a raster (``include_membrane_raster``).
        total_spikes = float(getattr(output, "total_spikes", 0.0) or 0.0)
        neuron_updates = int(getattr(output, "neuron_updates", 0) or 0)
        spikes = None
        if self.include_membrane_raster:
            graded = getattr(output, "spike_counts", None)
            if graded is not None:
                spikes = self._readout_raster(self.to_numpy(graded))

        if self.decode_mode == "rate" and spikes is not None:
            logits = np.asarray(spikes).sum(axis=0)

        layer_spikes = [float(value) for value in (getattr(output, "layer_spikes", None) or [])]
        spiking_neurons = int(self.metadata.extra.get("spiking_neurons", 0) or 0)
        hz = int(self.metadata.extra.get("hidden_neurons", 0) or spiking_neurons)
        extra = {
            "neuron_updates": neuron_updates,
            "total_spikes": total_spikes,
            "readout_spikes": float(getattr(output, "readout_spikes", 0.0) or 0.0),
            "layer_spikes": layer_spikes,
            "input_spikes": float(getattr(output, "input_spikes", 0.0) or 0.0),
            "encoder": getattr(self.encoder, "name", None),
            "decoder": self.decode_mode,
            "timesteps": timesteps,
            "spiking_neurons": spiking_neurons,
            "hidden_neurons": hz,
            "batch": int(np.asarray(logits).shape[0]),
        }
        return InferenceOutput(
            logits=np.asarray(logits),
            spikes=spikes,
            timesteps=timesteps,
            neuron_count=int(np.asarray(spikes).shape[-1]) if spikes is not None else 0,
            extra=extra,
        )

    @staticmethod
    def _readout_raster(graded: np.ndarray) -> np.ndarray | None:
        """Derive a binary readout raster from NeuroAudio's graded readout current.

        The threshold is the geometric midpoint of the transit, which preserves
        *event structure* for plotting but is not a hardware spike count; the
        authoritative counts come from ``total_spikes``/``layer_spikes``.
        """
        array = np.asarray(graded, dtype=np.float64)
        if array.ndim != 3:
            return None
        low, high = float(array.min()), float(array.max())
        if high <= low:
            return np.zeros_like(array)
        threshold = low + 0.5 * (high - low)
        return (array >= threshold).astype(np.float64)

    # ------------------------------------------------------------- metadata
    @property
    def model_cfg(self) -> Any:
        return getattr(self.model, "cfg", None)

    @staticmethod
    def _validate_encoder_geometry(model: Any, encoder: Any) -> None:
        """Fail fast when the encoder width disagrees with ``SNNConfig``.

        ``SNNModel.prepare_input`` reshapes each timestep's encoder width ``F``
        into ``(time_slices, input_dim)`` — it slices the *feature* axis, not
        time. The requirement is therefore::

            num_neurons % time_slices == 0
            num_neurons // time_slices == input_dim

        Checking it at construction turns a mid-run ``AdapterError`` into a
        configuration error that names both numbers.
        """
        if encoder is None:
            return
        neurons = getattr(encoder, "num_neurons", None)
        config = getattr(model, "cfg", None) or getattr(model, "config", None)
        time_slices = getattr(config, "time_slices", None)
        input_dim = getattr(config, "input_dim", None)
        if not neurons or not time_slices or not input_dim:
            return
        width, slices, expected = int(neurons), int(time_slices), int(input_dim)
        if width % slices or width // slices != expected:
            raise ConfigurationError(
                f"encoder '{getattr(encoder, 'name', 'unknown')}' emits {width} value(s) "
                f"per timestep; SNNConfig(time_slices={slices}, input_dim={expected}) "
                f"expects {expected} after slicing (input_dim must equal "
                f"{width} / {slices}). Use input_dim="
                f"{width // slices if width % slices == 0 else 'num_neurons/time_slices'}"
                f", time_slices=1, or a narrower encoder."
            )

    def _infer_timesteps(self, model: Any) -> int:
        for attribute in ("timesteps", "T"):
            value = getattr(model, attribute, None)
            if isinstance(value, int) and value > 0:
                return value
        return 1

    def describe(self) -> AdapterMetadata:
        from neurobench._core.adapters._torch_utils import (
            model_size_bytes,
            parameter_count,
            primary_dtype,
            neuron_state_bytes,
        )

        cfg = self.model_cfg
        hidden = list(getattr(cfg, "hidden", []) or [])
        layers = len(hidden) + 1 if hidden else 0
        neurons = (sum(hidden) + int(getattr(cfg, "num_classes", 0) or 0)) if hidden else 0
        return AdapterMetadata(
            name=self.name,
            kind=self.kind,
            framework="neuroaudio",
            parameter_count=parameter_count(self.model),
            size_bytes=model_size_bytes(self.model),
            dtype=primary_dtype(self.model),
            state_bytes=neuron_state_bytes(self.model, neurons),
            extra={
                "encoder": getattr(self.encoder, "name", None),
                "encoder_steps": getattr(self.encoder, "steps", None),
                "decoder": self.decode_mode,
                "timesteps": self.timesteps,
                "input_dim": getattr(cfg, "input_dim", None),
                "hidden": hidden,
                "num_classes": getattr(cfg, "num_classes", None),
                "neuron": getattr(cfg, "neuron", None),
                "neuron_layers": layers,
                "spiking_neurons": neurons,
                "hidden_neurons": sum(hidden),
                "time_slices": getattr(cfg, "time_slices", None),
            },
        )


class SpikeEncoderAdapter(ModelAdapter):
    """Benchmark a NeuroAudio spike encoder as a model in its own right.

    Inputs are raw ``(N, C, T)`` audio features; the "prediction" is the argmax
    over encoded neuron activity, which is only meaningful for comparing
    encoders against each other (accuracy is reported as ``None`` when labels do
    not match the encoded width). The useful outputs are latency, event counts
    and the estimated encoder energy — the questions from the specification:
    how does an encoder change computational activity at fixed accuracy?
    """

    kind = "snn"

    def __init__(self, encoder: Any, *, name: str | None = None) -> None:
        super().__init__(encoder, name=name or f"encoder:{getattr(encoder, 'name', 'unknown')}")
        self.encoder = encoder  # explicit alias: the wrapped object is an encoder
        self.timesteps = int(getattr(encoder, "steps", 1) or 1)
        self.metadata = self.describe()

    def prepare_inputs(self, inputs: Any) -> Any:
        return inputs

    def infer(self, inputs: Any) -> InferenceOutput:
        features = self.to_numpy(inputs)
        try:
            encoded = self.encoder.encode(np.asarray(features))
        except Exception as exc:  # pragma: no cover - defensive
            raise AdapterError(f"Encoder failed: {exc}") from exc
        spikes = np.asarray(encoded).astype(np.float64)  # (N, steps, neurons)
        # Transpose to the framework convention (T, B, N).
        spikes = np.transpose(spikes, (1, 0, 2))
        counts = spikes.sum(axis=0)  # (B, neurons)
        return InferenceOutput(
            logits=counts,
            spikes=spikes,
            timesteps=int(spikes.shape[0]),
            neuron_count=int(spikes.shape[2]),
            extra={"encoder": getattr(self.encoder, "name", None)},
        )

    def describe(self) -> AdapterMetadata:
        encoder = self.encoder
        neurons = int(getattr(encoder, "num_neurons", 0) or 0)
        return AdapterMetadata(
            name=self.name,
            kind=self.kind,
            framework="neuroaudio",
            parameter_count=0,
            size_bytes=0,
            dtype="uint8",
            state_bytes=0,
            extra={
                "encoder": getattr(encoder, "name", None),
                "steps": int(getattr(encoder, "steps", 0) or 0),
                "neurons": neurons,
                "description": getattr(encoder, "description", ""),
            },
        )


def build_neuroaudio_benchmark(
    *,
    ann: Any | None = None,
    snn: Any | None = None,
    encoder: Any | None = None,
    features: Any,
    labels: Any,
    batch_size: int | None = None,
    seed: int = 42,
    experiment: str = "neuroaudio_ann_vs_snn",
    energy_profile: str | None = "lif_cpu_reference",
    repetitions: int = 20,
    warmup_iterations: int = 2,
    extra_models: dict[str, Any] | None = None,
) -> Any:
    """Assemble a ready-to-run NeuroBench ``Benchmark`` for NeuroAudio models.

    Parameters
    ----------
    ann, snn:
        Trained NeuroAudio models. ``ann`` is wrapped by a plain
        :class:`~neurobench._core.adapters.ann.ANNAdapter`; ``snn`` needs
        ``encoder`` so its input can be encoded.
    encoder:
        Fitted NeuroAudio spike encoder (required when ``snn`` is given).
    features, labels:
        Evaluation features ``(N, C, T)`` for the encoder and ``(N,)`` integer
        labels. ``(N, C)`` arrays are reshaped to a single time frame.
    extra_models:
        Additional ``{name: adapter}`` entries (for example a
        :class:`SpikeEncoderAdapter` per encoder variant).

    Returns
    -------
    neurobench.Benchmark
        Configured with NeuroAudio-specific dataset metadata and the timing
        protocol requested by the spec.
    """
    # The package is only needed to *build* a bridge adapter; pre-built models
    # (e.g. a torch module or an existing adapter) need nothing extra.
    if snn is not None and not isinstance(snn, NeuroAudioSNNAdapter):
        import_sibling("neuroaudio")  # actionable error when missing
    from neurobench import Benchmark, BenchmarkConfig
    from neurobench._core.adapters.ann import ANNAdapter
    from neurobench._core.benchmark.configuration import TimingConfig
    from neurobench.benchmarks.models import make_batches

    if ann is None and snn is None and not extra_models:
        raise ConfigurationError("Provide at least one of ann=, snn= or extra_models=")
    if snn is not None and encoder is None:
        raise ConfigurationError("snn= requires encoder= so its input can be spike-encoded")

    models: dict[str, Any] = {}
    if ann is not None:
        models["ANN"] = ANNAdapter(ann, name="ANN")
    if snn is not None:
        models["SNN"] = NeuroAudioSNNAdapter(snn, encoder, name="SNN")
    for name, adapter in (extra_models or {}).items():
        models[name] = adapter

    inputs, targets = _as_feature_batches(features, labels)
    batches = make_batches(inputs, targets, batch_size=batch_size or max(1, min(64, inputs.shape[0])))

    config = BenchmarkConfig(
        experiment=experiment,
        dataset_name=NEUROAUDIO_DATASET,
        dataset_version="1",
        dataset_split="test",
        seed=seed,
        batch_size=batch_size,
        energy_profile=energy_profile,
        timing=TimingConfig(warmup_iterations=warmup_iterations, repetitions=repetitions),
        notes="NeuroAudio integration: latency includes spike encoding by default.",
    ).validate()
    return Benchmark(dataset=batches, models=models, config=config)


def _as_feature_batches(features: Any, labels: Any):
    """Normalise ``(N, C, T)`` features and labels into tensors."""
    import torch

    array = np.asarray(features, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.ndim == 2:
        # Ambiguous (N, C) vs (C, T); treat as one frame per sample unless the
        # labels say otherwise.
        label_array = np.asarray(labels).reshape(-1)
        if label_array.shape[0] != array.shape[0]:
            array = array[None, ...]
    tensor_features = torch.as_tensor(array)
    tensor_labels = torch.as_tensor(np.asarray(labels).reshape(-1).astype(np.int64))
    if tensor_labels.shape[0] != tensor_features.shape[0]:
        raise ConfigurationError(
            f"features has {tensor_features.shape[0]} samples but labels has "
            f"{tensor_labels.shape[0]}; expected one label per feature tensor."
        )
    return tensor_features, tensor_labels


def describe_neuroaudio() -> dict[str, Any]:
    """Availability report for the NeuroAudio package."""
    from neurobench.integrations._deps import inspect_integration

    return inspect_integration("neuroaudio").as_dict()


__all__ = [
    "NEUROAUDIO_DATASET",
    "NeuroAudioSNNAdapter",
    "SpikeEncoderAdapter",
    "build_neuroaudio_benchmark",
    "describe_neuroaudio",
]
