"""Sensor2Spike integration: benchmark encoders and SNN readout backends.

Sensor2Spike owns two extension contracts:

* ``SpikeEncoder`` — ``fit(data, fs)`` then ``transform(data, fs) -> SpikeTrain``
  where ``SpikeTrain.spikes`` is ``(n_steps, n_neurons)`` binary,
* ``SNNBackend`` — ``fit(spikes, labels)`` then ``predict(spikes)``.

Both are pure NumPy, so a benchmark of them measures the real encoder/readout
cost without a torch dependency. Two adapters cover the questions the
specification asks about encoders:

* :class:`Sensor2SpikeEncoderAdapter` — cost and event budget of one encoder.
* :class:`Sensor2SpikeBackendAdapter` — accuracy/latency/memory of a fitted
  readout, including its spike-driven activity accounting.

Example
-------
>>> from neurobench.integrations.sensor2spike import encoder_comparison_benchmark
>>> benchmark = encoder_comparison_benchmark(
...     encoders={"rate": rate_cfg, "latency": latency_cfg, "delta": delta_cfg},
...     signals=windows, labels=labels, fs=100.0,
... )
>>> results = benchmark.run()
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from neurobench._core.adapters.base import AdapterMetadata, InferenceOutput, ModelAdapter
from neurobench._core.exceptions import AdapterError, ConfigurationError
from neurobench.integrations._deps import import_sibling

#: Dataset descriptor recorded for synthetic/sensor windows.
SENSOR2SPIKE_DATASET = "sensor windows (sensor2spike SpikeTrain contract)"


class Sensor2SpikeEncoderAdapter(ModelAdapter):
    """Benchmark a Sensor2Spike ``SpikeEncoder`` as a spiking "model".

    A Sensor2Spike encoder maps *one window* ``(n_samples, n_channels)`` to one
    ``SpikeTrain``. A NeuroBench batch ``(B, n_samples, n_channels)`` therefore
    contains ``B`` windows and yields a ``(steps, B, neurons)`` spike tensor.

    A plain ``(n_samples, n_channels)`` batch is interpreted as ``B`` identical
    copies of the same window shape only when it cannot be a single window per
    sample; pass 3-D input to be unambiguous. ``infer`` reports the resulting
    spike tensor, so NeuroBench's activity and energy layers describe the
    encoder's own event budget.
    """

    kind = "snn"

    def __init__(
        self,
        encoder: Any,
        *,
        name: str | None = None,
        fs: float | None = None,
        batch_axis: str = "samples",
    ) -> None:
        super().__init__(encoder, name=name or f"encoder:{getattr(encoder, 'name', 'unknown')}")
        self.encoder = encoder
        self.fs = fs or getattr(encoder, "fs_", None)
        self.batch_axis = batch_axis
        self.timesteps = int(getattr(encoder, "n_steps_", 0) or self._probe_steps() or 1)
        self.metadata = self.describe()

    def _probe_steps(self) -> int | None:
        """Determine the encoder's step count without consuming data."""
        for attribute in ("steps", "n_steps"):
            value = getattr(self.encoder, attribute, None)
            if isinstance(value, int) and value > 0:
                return value
        return None

    # --------------------------------------------------------------- inputs
    def prepare_inputs(self, inputs: Any) -> np.ndarray:
        """Return a batch of windows as ``(B, n_samples, n_channels)``."""
        array = np.asarray(inputs, dtype=np.float64)
        if array.ndim == 1:
            array = array.reshape(1, -1, 1)
        elif array.ndim == 2:
            # A single window shape (n_samples, n_channels) cannot be told apart
            # from a batch of scalars; treat it as one window replicated per row
            # only when the encoder was fitted on that many channels.
            channels = int(getattr(self.encoder, "n_channels_", 0) or 0)
            if channels and array.shape[1] == channels:
                array = array[None, :, :]
            elif channels:
                array = array.reshape(array.shape[0], -1, channels)
            else:
                array = array[None, :, :]
        elif array.ndim > 3:
            array = array.reshape(array.shape[0], -1, array.shape[-1])
        return array

    def _encode_window(self, window: np.ndarray) -> np.ndarray:
        """Encode one ``(n_samples, n_channels)`` window into ``(steps, neurons)``."""
        channels = int(getattr(self.encoder, "n_channels_", 0) or 0)
        data = window
        if channels and window.shape[1] != channels:
            if window.shape[0] == channels:  # stored channels-first
                data = window.T
            else:
                raise AdapterError(
                    f"encoder was fitted on {channels} channel(s) but received "
                    f"{window.shape[1]}; pass windows shaped (n_samples, n_channels)"
                )
        try:
            train = self.encoder.transform(data, fs=self.fs)
        except Exception as exc:  # pragma: no cover - defensive
            raise AdapterError(f"sensor2spike encoder failed: {exc}") from exc
        return np.asarray(train.spikes, dtype=np.float64)

    # -------------------------------------------------------------- forward
    def infer(self, inputs: Any) -> InferenceOutput:
        windows = self.prepare_inputs(inputs)
        trains = [self._encode_window(window) for window in windows]

        # Each train is (steps, neurons); stack to (steps, batch, neurons).
        steps = min(train.shape[0] for train in trains)
        neurons = min(train.shape[1] for train in trains)
        spikes = np.stack([train[:steps, :neurons] for train in trains], axis=1)
        counts = spikes.sum(axis=0)
        return InferenceOutput(
            logits=counts,
            spikes=spikes,
            timesteps=int(steps),
            neuron_count=int(neurons),
            extra={
                "total_spikes": float(spikes.sum()),
                "neuron_updates": int(steps * len(trains) * neurons),
                "encoder": getattr(self.encoder, "name", None),
            },
        )

    # ------------------------------------------------------------- metadata
    def describe(self) -> AdapterMetadata:
        channels = int(getattr(self.encoder, "n_channels_", 0) or 0)
        neurons = int(getattr(self.encoder, "n_neurons_", 0) or 0)
        return AdapterMetadata(
            name=self.name,
            kind=self.kind,
            framework="sensor2spike",
            parameter_count=0,
            size_bytes=0,
            dtype="uint8",
            state_bytes=0,
            extra={
                "encoder": getattr(self.encoder, "name", None),
                "description": getattr(self.encoder, "description", ""),
                "channels": channels,
                "neurons": neurons,
                "timesteps": self.timesteps,
                "fs": self.fs,
                "dt": getattr(self.encoder, "dt", None),
            },
        )


class Sensor2SpikeBackendAdapter(ModelAdapter):
    """Benchmark a fitted Sensor2Spike ``SNNBackend`` readout.

    Inputs are raw sensor windows; the encoder call and the readout pass both
    happen inside ``infer`` so latency matches Sensor2Spike's own end-to-end
    ``train_evaluate`` boundary. ``predict`` returns class indices, and the
    scores come from ``_predict_scores`` so accuracy metrics can use confidence
    ordering (top-k) when available.
    """

    kind = "snn"

    def __init__(
        self,
        backend: Any,
        encoder: Any,
        *,
        name: str | None = None,
        fs: float | None = None,
    ) -> None:
        super().__init__(backend, name=name or f"backend:{getattr(backend, 'name', 'unknown')}")
        self.backend = backend
        self.encoder = encoder
        self.fs = fs or getattr(encoder, "fs_", None)
        self.timesteps = 1
        self.metadata = self.describe()

    def prepare_inputs(self, inputs: Any) -> np.ndarray:
        """Return a batch of windows as ``(B, n_samples, n_channels)``."""
        return _as_windows(inputs, self.encoder)

    def _spike_trains(self, windows: np.ndarray) -> list[Any]:
        trains = []
        for window in windows:
            data = _align_channels(window, self.encoder)
            try:
                trains.append(self.encoder.transform(data, fs=self.fs))
            except Exception as exc:  # pragma: no cover - defensive
                raise AdapterError(f"sensor2spike encoder failed: {exc}") from exc
        return trains

    def infer(self, inputs: Any) -> InferenceOutput:
        windows = self.prepare_inputs(inputs)
        trains = self._spike_trains(windows)
        try:
            features = self.backend.features(trains)
            scores = self.backend._predict_scores(features)
        except Exception as exc:  # pragma: no cover - defensive
            raise AdapterError(f"sensor2spike backend failed: {exc}") from exc

        # Stack the encoded trains for activity accounting.
        steps = min(train.spikes.shape[0] for train in trains)
        neurons = min(train.spikes.shape[1] for train in trains)
        spikes = np.stack(
            [np.asarray(train.spikes, dtype=np.float64)[:steps, :neurons] for train in trains],
            axis=1,
        )
        return InferenceOutput(
            logits=np.asarray(scores),
            spikes=spikes,
            timesteps=int(steps),
            neuron_count=int(neurons),
            extra={
                "total_spikes": float(spikes.sum()),
                "neuron_updates": int(steps * len(trains) * neurons),
                "backend": getattr(self.backend, "name", None),
                "encoder": getattr(self.encoder, "name", None),
            },
        )

    def describe(self) -> AdapterMetadata:
        parameters = int(getattr(self.backend, "n_parameters", 0) or 0)
        return AdapterMetadata(
            name=self.name,
            kind=self.kind,
            framework="sensor2spike",
            parameter_count=parameters,
            size_bytes=parameters * 4,  # float64 readout weights
            dtype="float64",
            state_bytes=0,
            extra={
                "backend": getattr(self.backend, "name", None),
                "description": getattr(self.backend, "description", ""),
                "encoder": getattr(self.encoder, "name", None),
                "n_classes": getattr(self.backend, "n_classes_", None),
                "fs": self.fs,
            },
        )


def encoder_comparison_benchmark(
    *,
    encoders: Mapping[str, Any],
    signals: Any,
    labels: Any,
    fs: float,
    batch_size: int | None = None,
    seed: int = 42,
    experiment: str = "sensor2spike_encoder_comparison",
    repetitions: int = 20,
    warmup_iterations: int = 2,
    energy_profile: str | None = "lif_cpu_reference",
) -> Any:
    """Benchmark several encoders on the same windows, side by side.

    Parameters
    ----------
    encoders:
        ``{label: encoder_name_or_config}``; each entry is resolved through
        ``sensor2spike.build_encoder`` and fitted on ``signals``.
    signals:
        Windows shaped ``(B, n_samples, n_channels)``. A 2-D array is treated as
        one window shape used for every sample.
    labels:
        Integer labels, one per window; encoder accuracy is not a meaningful
        metric and is reported as such.
    fs:
        Sampling rate in Hz for the windows.

    Returns
    -------
    neurobench.Benchmark
    """
    module = import_sibling("sensor2spike")
    build_encoder = module.build_encoder

    if not encoders:
        raise ConfigurationError("encoders must contain at least one entry")
    array = np.asarray(signals, dtype=np.float64)
    if array.ndim == 2:
        array = array[None, :, :]
    if array.ndim != 3:
        raise ConfigurationError(
            "signals must be shaped (n_windows, n_samples, n_channels); "
            f"got shape {array.shape}"
        )
    targets = np.asarray(labels).reshape(-1)
    if targets.shape[0] != array.shape[0]:
        raise ConfigurationError(
            f"signals has {array.shape[0]} windows but labels has {targets.shape[0]} entries"
        )

    models = {}
    for label, config in encoders.items():
        # Fit on the concatenation of every window: the encoder learns one
        # per-channel range shared by all windows.
        stacked = array.reshape(-1, array.shape[-1])
        encoder = build_encoder(config).fit(stacked, fs=fs)
        models[label] = Sensor2SpikeEncoderAdapter(encoder, name=label, fs=fs)

    return _build_benchmark(
        dataset=(array, targets),
        models=models,
        experiment=experiment,
        seed=seed,
        batch_size=batch_size,
        repetitions=repetitions,
        warmup_iterations=warmup_iterations,
        energy_profile=energy_profile,
        notes="sensor2spike encoder comparison: accuracy is not defined for encoder-only models.",
    )


def backend_benchmark(
    *,
    backends: Mapping[str, Any],
    encoder: Any,
    signals: Any,
    labels: Any,
    fs: float,
    batch_size: int | None = None,
    seed: int = 42,
    experiment: str = "sensor2spike_backend_comparison",
    repetitions: int = 20,
    energy_profile: str | None = "lif_cpu_reference",
) -> Any:
    """Compare fitted readout backends behind one fixed encoder."""
    import_sibling("sensor2spike")
    array = np.asarray(signals, dtype=np.float64)
    targets = np.asarray(labels).reshape(-1).astype(np.int64)
    models = {
        label: Sensor2SpikeBackendAdapter(backend, encoder, name=label, fs=fs)
        for label, backend in backends.items()
    }
    return _build_benchmark(
        dataset=(array, targets),
        models=models,
        experiment=experiment,
        seed=seed,
        batch_size=batch_size,
        repetitions=repetitions,
        energy_profile=energy_profile,
        notes="sensor2spike backend comparison behind one fixed encoder.",
    )


def _build_benchmark(
    *,
    dataset: Any,
    models: dict[str, ModelAdapter],
    experiment: str,
    seed: int,
    batch_size: int | None,
    repetitions: int,
    warmup_iterations: int = 2,
    energy_profile: str | None,
    notes: str,
) -> Any:
    import torch

    from neurobench import Benchmark, BenchmarkConfig
    from neurobench._core.benchmark.configuration import TimingConfig

    inputs, targets = dataset
    tensor_inputs = torch.as_tensor(np.asarray(inputs, dtype=np.float32))
    tensor_targets = torch.as_tensor(np.asarray(targets).astype(np.int64))
    config = BenchmarkConfig(
        experiment=experiment,
        dataset_name=SENSOR2SPIKE_DATASET,
        dataset_split="test",
        seed=seed,
        batch_size=batch_size,
        energy_profile=energy_profile,
        timing=TimingConfig(warmup_iterations=warmup_iterations, repetitions=repetitions),
        notes=notes,
    ).validate()
    return Benchmark(dataset=(tensor_inputs, tensor_targets), models=models, config=config)


def _channel_count(encoder: Any) -> int:
    return int(getattr(encoder, "n_channels_", 0) or 0)


def _as_windows(inputs: Any, encoder: Any) -> np.ndarray:
    """Normalise a NeuroBench batch into ``(B, n_samples, n_channels)`` windows."""
    array = np.asarray(inputs, dtype=np.float64)
    channels = _channel_count(encoder)
    if array.ndim == 1:
        return array.reshape(1, -1, 1)
    if array.ndim == 2:
        if channels and array.shape[1] == channels:
            return array[None, :, :]  # one window, one row per time sample
        if channels and array.shape[1] % channels == 0:
            width = array.shape[1] // channels
            return array.reshape(array.shape[0], width, channels)
        return array[None, :, :]
    if array.ndim > 3:
        return array.reshape(array.shape[0], -1, array.shape[-1])
    return array


def _align_channels(window: np.ndarray, encoder: Any) -> np.ndarray:
    """Orient one window as ``(n_samples, n_channels)`` for ``encoder``."""
    channels = _channel_count(encoder)
    if not channels or window.shape[1] == channels:
        return window
    if window.shape[0] == channels:
        return window.T
    raise AdapterError(
        f"encoder was fitted on {channels} channel(s) but received {window.shape[1]}; "
        "pass windows shaped (n_samples, n_channels)"
    )


def describe_sensor2spike() -> dict[str, Any]:
    """Availability report for the sensor2spike package."""
    from neurobench.integrations._deps import inspect_integration

    return inspect_integration("sensor2spike").as_dict()


__all__ = [
    "SENSOR2SPIKE_DATASET",
    "Sensor2SpikeBackendAdapter",
    "Sensor2SpikeEncoderAdapter",
    "backend_benchmark",
    "describe_sensor2spike",
    "encoder_comparison_benchmark",
]
