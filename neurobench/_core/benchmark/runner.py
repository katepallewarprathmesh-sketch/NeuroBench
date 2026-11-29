"""Benchmark execution engine.

The runner orchestrates the nine execution stages from the specification:

1. validate the benchmark configuration,
2. initialise each model adapter,
3. prepare evaluation inputs,
4. perform warm-up execution,
5. run timed inference repetitions,
6. collect model outputs,
7. calculate metrics,
8. aggregate results,
9. export benchmark data (handled by the results container).

Model failures are captured per model so one broken adapter cannot abort a
multi-model comparison.
"""

from __future__ import annotations

import dataclasses
import platform
import sys
import time
from typing import Any

import numpy as np

from neurobench._core.adapters.base import ModelAdapter
from neurobench._core.benchmark.configuration import BenchmarkConfig
from neurobench._core.benchmark.dataset import EvaluationData
from neurobench._core.energy.estimator import EnergyEstimate, estimate_energy
from neurobench._core.exceptions import BenchmarkExecutionError, ConfigurationError
from neurobench._core.metrics.activity import compute_activity_metrics
from neurobench._core.metrics.classification import compute_classification_metrics
from neurobench._core.metrics.latency import LatencyMeasurement, measure_latency
from neurobench._core.metrics.memory import (
    accelerator_peak_bytes,
    measure_memory,
    peak_process_bytes,
    reset_peak_process_memory,
)
from neurobench._core.metrics.ops import count_macs, estimate_fanout
from neurobench._core.results.aggregation import BenchmarkResults, ModelResult

#: ``InferenceOutput.extra`` keys treated as authoritative activity counts.
_REPORTED_ACTIVITY_KEYS = ("total_spikes", "neuron_updates", "synaptic_operations")

#: Classification fields kept when the corresponding metric is disabled.
_CLASSIFICATION_KEYS = {
    "accuracy": ("accuracy",),
    "precision": ("precision",),
    "recall": ("recall",),
    "f1": ("f1",),
    "confusion_matrix": ("confusion_matrix",),
}


@dataclasses.dataclass
class _Predictions:
    """Decoded predictions and score matrices for the whole evaluation set."""

    labels: np.ndarray
    predicted: np.ndarray
    scores: np.ndarray
    spikes: list[np.ndarray] = dataclasses.field(default_factory=list)
    #: Authoritative activity totals reported by the adapter (all layers).
    reported: dict[str, float] = dataclasses.field(default_factory=dict)


class BenchmarkRunner:
    """Execute a benchmark configuration across a set of registered models."""

    def __init__(
        self,
        config: BenchmarkConfig | None = None,
        *,
        dataset: Any | None = None,
        name: str | None = None,
    ) -> None:
        self.config = (config or BenchmarkConfig.from_defaults()).validate()
        self.dataset = (
            EvaluationData(dataset, batch_size=self.config.batch_size, seed=self.config.seed)
            if dataset is not None
            else None
        )
        self.name = name or self.config.experiment
        self._models: dict[str, ModelAdapter] = {}

    # ------------------------------------------------------------- registry
    def add_model(self, name: str, adapter: ModelAdapter) -> "BenchmarkRunner":
        """Register a model adapter under ``name``."""
        if not name:
            raise ConfigurationError("Model name must be a non-empty string")
        if not isinstance(adapter, ModelAdapter):
            raise ConfigurationError(
                f"Expected a ModelAdapter for {name!r}; got {type(adapter).__name__}. "
                "Use neurobench.adapters.wrap() to convert raw models."
            )
        if name in self._models:
            raise ConfigurationError(f"Model {name!r} is already registered")
        self._models[name] = adapter
        return self

    def remove_model(self, name: str) -> None:
        self._models.pop(name, None)

    @property
    def models(self) -> dict[str, ModelAdapter]:
        return dict(self._models)

    # ------------------------------------------------------------------ run
    def run(self) -> BenchmarkResults:
        """Execute every registered model and return aggregated results."""
        if self.dataset is None:
            raise BenchmarkExecutionError("No dataset supplied to the benchmark runner")
        if not self._models:
            raise BenchmarkExecutionError("No models registered for benchmarking")
        self.config.validate()
        self._seed_everything()

        model_results: dict[str, ModelResult] = {}
        for name, adapter in self._models.items():
            model_results[name] = self._run_single(name, adapter)

        return BenchmarkResults(
            experiment=self.config.experiment,
            dataset=self.config.dataset_name,
            seed=self.config.seed,
            models=model_results,
            metadata=self._reproducibility_metadata(model_results),
            config=self.config.as_dict(),
        )

    # -------------------------------------------------------- single model
    def _run_single(self, name: str, adapter: ModelAdapter) -> ModelResult:
        result = ModelResult(name=name, kind=adapter.kind)
        errors: list[str] = []

        try:
            adapter.initialise()
            metadata = adapter.describe()
            result.metadata = metadata.as_dict()
        except Exception as exc:  # pragma: no cover - defensive
            result.errors = [f"initialise: {exc}"]
            return result

        # ------------------------------------------- predictions & accuracy
        predictions: _Predictions | None = None
        try:
            predictions = self._collect_predictions(adapter)
            result.classification = self._classification_bundle(predictions)
        except Exception as exc:
            errors.append(f"metrics: {exc}")

        # ------------------------------------------------------ SNN activity
        if adapter.kind == "snn" and self.config.enabled("spike_activity") and predictions is not None:
            try:
                activity = self._activity_metrics(adapter, predictions)
                if activity is not None:
                    result.activity = activity.as_dict()
            except Exception as exc:
                errors.append(f"activity: {exc}")

        # ------------------------------------------------------ latency timing
        latency: LatencyMeasurement | None = None
        if self.config.enabled("latency"):
            try:
                latency = self._measure_latency(adapter)
                result.latency = latency.as_dict(include_samples=True)
            except Exception as exc:
                errors.append(f"latency: {exc}")

        # ------------------------------------------------------------ memory
        if self.config.enabled("memory"):
            try:
                memory = measure_memory(adapter.model, state_bytes=int(metadata.state_bytes))
                data = memory.as_dict()
                # Prefer adapter-reported parameter sizing (covers callables).
                data["parameter_bytes"] = int(metadata.size_bytes)
                data["total_bytes"] = int(metadata.size_bytes + metadata.state_bytes)
                data["parameter_mb"] = round(metadata.size_bytes / 2**20, 6)
                data["state_mb"] = round(metadata.state_bytes / 2**20, 6)
                result.memory = data
            except Exception as exc:
                errors.append(f"memory: {exc}")

        # ------------------------------------------------------------ energy
        if self.config.enabled("energy") and self.config.energy_profile:
            try:
                result.energy = self._estimate_energy(name, adapter, metadata).as_dict()
            except Exception as exc:
                errors.append(f"energy: {exc}")

        result.errors = errors
        return result

    # ----------------------------------------------------------- prediction
    def _collect_predictions(self, adapter: ModelAdapter) -> _Predictions:
        """Run every batch once and collect labels, predictions and spikes."""
        assert self.dataset is not None
        labels: list[np.ndarray] = []
        predicted: list[np.ndarray] = []
        scores: list[np.ndarray] = []
        spikes: list[np.ndarray] = []
        reported: dict[str, float] = {}

        for batch in self.dataset.batches:
            adapter.reset_state()
            prepared = adapter.prepare_inputs(batch.inputs)
            output = adapter.infer(prepared)
            decoded = adapter.decode(output)
            labels.append(_as_label_array(batch.targets))
            predicted.append(np.asarray(decoded).reshape(-1).astype(np.int64))
            scores.append(_as_score_matrix(output.logits, decoded.shape[0]))
            if output.spikes is not None:
                spikes.append(np.asarray(output.spikes))
            for key in _REPORTED_ACTIVITY_KEYS:
                value = output.extra.get(key)
                if value is not None:
                    reported[key] = reported.get(key, 0.0) + float(value)
        return _Predictions(
            labels=np.concatenate(labels) if labels else np.empty(0, dtype=np.int64),
            predicted=np.concatenate(predicted) if predicted else np.empty(0, dtype=np.int64),
            scores=np.concatenate(scores) if scores else np.empty((0, 0)),
            spikes=spikes,
            reported=reported,
        )

    def _activity_metrics(self, adapter: ModelAdapter, predictions: _Predictions):
        """Compute activity, preferring adapter-reported all-layer totals.

        Adapters whose recorded raster covers only part of the network (or that
        report no raster at all) set ``extra["total_spikes"]``; in that case a
        synthetic single-timestep tensor of the right shape carries the totals
        into :func:`compute_activity_metrics`, which rebuilds rates from them.
        """
        reported = predictions.reported
        fan_out = estimate_fanout(adapter.model)

        if predictions.spikes:
            stacked = np.concatenate(predictions.spikes, axis=1)
            if stacked.size:
                return compute_activity_metrics(
                    stacked,
                    fan_out=fan_out,
                    timestep=self.config.simulation_timestep,
                    reported=reported or None,
                )
        if reported.get("total_spikes") is None:
            return None
        # No raster available: synthesise a shape that preserves neurons/batch.
        extra = dict(adapter.metadata.extra)
        neurons = max(1, int(extra.get("spiking_neurons") or extra.get("neurons") or 1))
        timesteps = int(extra.get("timesteps") or adapter.timesteps or 1)
        batch = int(predictions.reported.get("batch") or len(predictions.labels) or 1)
        synthetic = np.zeros((max(1, timesteps), max(1, batch), neurons), dtype=np.float64)
        return compute_activity_metrics(
            synthetic,
            fan_out=fan_out,
            timestep=self.config.simulation_timestep,
            reported=reported,
        )

    def _classification_bundle(self, predictions: _Predictions) -> dict[str, Any]:
        """Compute classification metrics and trim disabled ones."""
        bundle = compute_classification_metrics(
            predictions.labels,
            predictions.predicted,
            scores=predictions.scores if predictions.scores.size else None,
        )
        enabled = set(self.config.metrics)
        dropped: set[str] = set()
        for metric, keys in _CLASSIFICATION_KEYS.items():
            if metric not in enabled:
                dropped.update(keys)
        for key in dropped:
            bundle.pop(key, None)
        return bundle

    # -------------------------------------------------------------- latency
    def _measure_latency(self, adapter: ModelAdapter) -> LatencyMeasurement:
        """Time pure model execution on a representative batch."""
        assert self.dataset is not None
        batch = self.dataset.representative_batch()

        preprocessing_samples: list[float] = []
        if self.config.timing.measure_preprocessing:
            for _ in range(self.config.timing.repetitions):
                start = time.perf_counter()
                adapter.prepare_inputs(batch.inputs)
                preprocessing_samples.append((time.perf_counter() - start) * 1_000.0)

        prepared = adapter.prepare_inputs(batch.inputs)

        def execute() -> None:
            adapter.reset_state()
            adapter.infer(prepared)

        reset_peak_process_memory()
        return measure_latency(
            execute,
            batch_size=len(batch),
            warmup_iterations=self.config.timing.warmup_iterations,
            repetitions=self.config.timing.repetitions,
            device=self.config.device,
            sync_cuda=self.config.timing.sync_cuda,
            preprocessing_samples_ms=preprocessing_samples,
        )

    # --------------------------------------------------------------- energy
    def _estimate_energy(
        self,
        name: str,
        adapter: ModelAdapter,
        metadata: Any,
    ) -> EnergyEstimate:
        assert self.dataset is not None
        batch = self.dataset.representative_batch()
        prepared = adapter.prepare_inputs(batch.inputs)
        profile = self.config.energy_profile or "lif_cpu_reference"

        if adapter.kind == "snn":
            adapter.reset_state()
            output = adapter.infer(prepared)
            reported = {
                key: output.extra[key]
                for key in _REPORTED_ACTIVITY_KEYS
                if output.extra.get(key) is not None
            }
            if output.spikes is not None:
                activity = compute_activity_metrics(
                    output.spikes,
                    fan_out=estimate_fanout(adapter.model),
                    reported=reported or None,
                )
            elif reported.get("total_spikes") is not None:
                # Adapter reports all-layer totals without materialising a raster.
                activity = compute_activity_metrics(
                    np.zeros((1, 1, 1), dtype=np.float64),
                    fan_out=estimate_fanout(adapter.model),
                    reported=reported,
                )
            else:
                raise BenchmarkExecutionError(
                    "SNN adapter reported neither spikes nor activity counts; "
                    "energy estimation requires recorded activity"
                )
            return estimate_energy(
                name,
                kind="snn",
                profile=profile,
                precision=self.config.precision,
                parameter_bytes=int(metadata.size_bytes),
                synaptic_operations=activity.synaptic_operations,
                neuron_updates=activity.neuron_updates,
            )

        mac_operations = count_macs(adapter.model, prepared)
        if mac_operations == 0:
            # Fall back to a parameter-derived estimate for plain callables.
            mac_operations = int(metadata.parameter_count / 2) * len(batch)
        return estimate_energy(
            name,
            kind="ann",
            profile=profile,
            precision=self.config.precision,
            parameter_bytes=int(metadata.size_bytes),
            mac_operations=int(mac_operations),
        )

    # ------------------------------------------------------------- metadata
    def _reproducibility_metadata(self, model_results: dict[str, ModelResult]) -> dict[str, Any]:
        """Collect versions, device and dataset descriptors for the report."""
        assert self.dataset is not None
        first_inputs = self.dataset.representative_batch().inputs
        batch_size = int(getattr(first_inputs, "shape", (len(first_inputs),))[0])
        metadata: dict[str, Any] = {
            "dataset_name": self.config.dataset_name,
            "dataset_version": self.config.dataset_version,
            "dataset_split": self.config.dataset_split,
            "num_batches": self.dataset.num_batches,
            "num_samples": self.dataset.num_samples,
            "batch_size": batch_size,
            "input_shape": list(self.dataset.input_shape or ()),
            "num_classes": self.dataset.num_classes,
            "seed": self.config.seed,
            "device": self.config.device,
            "precision": self.config.precision or "model-default",
            "simulation_timestep": self.config.simulation_timestep,
            "timing": self.config.timing.as_dict(),
            "energy_profile": self.config.energy_profile,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "peak_process_bytes_run": peak_process_bytes(),
            "peak_accelerator_bytes_run": accelerator_peak_bytes(),
            "model_errors": {
                name: list(result.errors)
                for name, result in model_results.items()
                if result.errors
            },
        }
        try:  # pragma: no cover - torch is optional outside the reference env
            import torch

            metadata["torch"] = torch.__version__
            metadata["cuda_available"] = bool(torch.cuda.is_available())
        except Exception:
            metadata["torch"] = None
            metadata["cuda_available"] = False
        if self.config.notes:
            metadata["notes"] = self.config.notes
        return metadata

    # ----------------------------------------------------------------- seed
    def _seed_everything(self) -> None:
        """Fix NumPy, Python and torch RNG seeds before execution."""
        seed = self.config.seed
        np.random.seed(seed)
        try:
            import random

            random.seed(seed)
        except Exception:  # pragma: no cover
            pass
        try:  # pragma: no cover - torch optional
            import torch

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except Exception:
            pass


def _as_label_array(targets: Any) -> np.ndarray:
    """Normalise targets to a 1-D integer label array."""
    array = targets.detach().cpu().numpy() if hasattr(targets, "detach") else np.asarray(targets)
    array = np.asarray(array)
    if array.ndim > 1:
        array = array.reshape(array.shape[0], -1)
        array = array.argmax(axis=-1) if array.shape[1] > 1 else array.reshape(-1)
    return array.reshape(-1).astype(np.int64)


def _as_score_matrix(logits: np.ndarray, expected_rows: int) -> np.ndarray:
    """Ensure logits form a ``(rows, classes)`` float score matrix."""
    array = np.asarray(logits, dtype=np.float64)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.shape[0] != expected_rows and array.shape[0] == 1:
        array = np.repeat(array, expected_rows, axis=0)
    return array


__all__ = ["BenchmarkRunner"]
