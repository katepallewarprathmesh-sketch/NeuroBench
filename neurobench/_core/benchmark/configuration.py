"""Benchmark configuration objects.

A configuration fully determines how an experiment runs: which metrics are
computed, how many warm-up and timed repetitions are executed, how energy is
estimated and what reproducibility metadata is recorded alongside the results.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from neurobench._core.exceptions import ConfigurationError

#: Alias kept for backwards compatibility with early prototypes.
ConfigError = ConfigurationError

#: Metrics every benchmark collects by default.
DEFAULT_METRICS = (
    "accuracy",
    "precision",
    "recall",
    "f1",
    "confusion_matrix",
    "latency",
    "memory",
    "spike_activity",
    "energy",
)


@dataclasses.dataclass
class TimingConfig:
    """Controls the latency measurement procedure.

    Attributes
    ----------
    warmup_iterations:
        Number of untimed executions before measurement starts.
    repetitions:
        Number of timed executions used to build the latency distribution.
    sync_cuda:
        Whether to call ``torch.cuda.synchronize`` before and after each timed
        execution on CUDA devices.
    measure_preprocessing:
        When ``True`` the input preparation step is timed separately and
        reported alongside pure model execution latency.
    """

    warmup_iterations: int = 3
    repetitions: int = 20
    sync_cuda: bool = True
    measure_preprocessing: bool = False

    def validate(self) -> None:
        if self.warmup_iterations < 0:
            raise ConfigurationError("warmup_iterations must be >= 0")
        if self.repetitions < 1:
            raise ConfigurationError("repetitions must be >= 1")

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TimingConfig":
        known = {field.name for field in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclasses.dataclass
class BenchmarkConfig:
    """Complete description of a NeuroBench experiment.

    Parameters
    ----------
    experiment:
        Human readable experiment identifier, recorded in every result.
    dataset_name, dataset_version, dataset_split:
        Dataset identifiers for reproducibility metadata.
    seed:
        Random seed applied to NumPy and torch before execution.
    batch_size:
        Optional batch size override; when ``None`` the dataset batches are
        used as-is.
    device:
        Execution device (``"cpu"``, ``"cuda"``, ``"cuda:0"``...).
    timing:
        :class:`TimingConfig` controlling latency measurement.
    energy_profile:
        Name of a registered energy profile, or ``None`` to disable estimation.
    metrics:
        Metric names to compute; defaults to :data:`DEFAULT_METRICS`.
    notes:
        Free-form experiment notes.
    """

    experiment: str = "neurobench_experiment"
    dataset_name: str = "unspecified"
    dataset_version: str = "unspecified"
    dataset_split: str = "test"
    seed: int = 42
    batch_size: int | None = None
    device: str = "cpu"
    #: Numerical precision override; ``None`` keeps each energy profile's own
    #: reference precision and reports the model dtype instead.
    precision: str | None = None
    input_shape: tuple[int, ...] | None = None
    simulation_timestep: float | None = None
    timing: TimingConfig = dataclasses.field(default_factory=TimingConfig)
    energy_profile: str | None = "lif_cpu_reference"
    metrics: tuple[str, ...] = DEFAULT_METRICS
    notes: str = ""

    # ----------------------------------------------------------- validation
    def validate(self) -> "BenchmarkConfig":
        """Validate the configuration, raising :class:`ConfigurationError`."""
        if not self.experiment or not isinstance(self.experiment, str):
            raise ConfigurationError("experiment must be a non-empty string")
        if self.seed < 0:
            raise ConfigurationError("seed must be non-negative")
        if self.batch_size is not None and self.batch_size <= 0:
            raise ConfigurationError("batch_size must be positive when set")
        if not isinstance(self.device, str) or not self.device:
            raise ConfigurationError("device must be a non-empty string")
        if self.energy_profile is not None and not isinstance(self.energy_profile, str):
            raise ConfigurationError("energy_profile must be a string or None")
        if self.precision is not None:
            from neurobench._core.energy.profiles import PRECISION_SCALE

            if self.precision not in PRECISION_SCALE:
                raise ConfigurationError(
                    f"Unsupported precision {self.precision!r}; "
                    f"choose from {sorted(PRECISION_SCALE)} or None"
                )
        unknown = [name for name in self.metrics if name not in DEFAULT_METRICS]
        if unknown:
            raise ConfigurationError(
                f"Unknown metric(s) {unknown}. Supported metrics: {list(DEFAULT_METRICS)}"
            )
        self.timing.validate()
        return self

    # ----------------------------------------------------------- utilities
    @classmethod
    def from_defaults(cls, **overrides: Any) -> "BenchmarkConfig":
        """Build a configuration with defaults, then apply keyword overrides."""
        return cls(**overrides).validate()

    def with_metrics(self, *metrics: str) -> "BenchmarkConfig":
        """Return a copy of the configuration restricted to ``metrics``."""
        return dataclasses.replace(self, metrics=tuple(metrics)).validate()

    def without_metrics(self, *metrics: str) -> "BenchmarkConfig":
        """Return a copy with the given metrics removed."""
        excluded = set(metrics)
        kept = tuple(name for name in self.metrics if name not in excluded)
        return dataclasses.replace(self, metrics=kept).validate()

    def enabled(self, metric: str) -> bool:
        """Return ``True`` when ``metric`` is part of this configuration."""
        return metric in self.metrics

    # --------------------------------------------------------- persistence
    def as_dict(self) -> dict[str, Any]:
        data = dataclasses.asdict(self)
        data["timing"] = self.timing.as_dict()
        data["metrics"] = list(self.metrics)
        if self.input_shape is not None:
            data["input_shape"] = list(self.input_shape)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BenchmarkConfig":
        payload = dict(data)
        timing = payload.pop("timing", None)
        metrics: Iterable[str] | None = payload.pop("metrics", None)
        input_shape = payload.get("input_shape", None)
        if input_shape is not None:
            payload["input_shape"] = tuple(input_shape)
        known = {field.name for field in dataclasses.fields(cls)}
        payload = {k: v for k, v in payload.items() if k in known}
        config = cls(**payload)
        if timing is not None:
            config.timing = TimingConfig.from_dict(timing)
        if metrics is not None:
            config.metrics = tuple(metrics)
        return config.validate()

    def save(self, path: str | Path) -> Path:
        """Write the configuration to ``path`` as JSON."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.as_dict(), indent=2), encoding="utf-8")
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "BenchmarkConfig":
        """Read a configuration previously written with :meth:`save`."""
        source = Path(path)
        if not source.exists():
            raise ConfigurationError(f"Configuration file not found: {source}")
        try:
            data = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:  # pragma: no cover - defensive
            raise ConfigurationError(f"Invalid configuration JSON in {source}: {exc}") from exc
        return cls.from_dict(data)

    def __post_init__(self) -> None:
        # Tolerate plain JSON-built values (lists instead of tuples).
        if isinstance(self.metrics, list):
            self.metrics = tuple(self.metrics)
        if isinstance(self.input_shape, list):
            self.input_shape = tuple(self.input_shape)
        # Common design-study mistake: scaling arithmetic cost twice because the
        # profile precision was not changed alongside the study precision.
        if self.precision == self.energy_profile and self.precision is not None:
            import warnings

            warnings.warn(
                f"precision and energy_profile are both {self.precision!r}: costs will be "
                "scaled by that precision twice. Leave precision=None to use the profile "
                "reference precision, or set a precision different from the profile name.",
                stacklevel=2,
            )
