"""Result containers and cross-model aggregation.

``ModelResult`` holds everything measured for one model; ``BenchmarkResults``
groups them with the experiment metadata and provides comparison, export and
Pareto analysis helpers.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from neurobench._core.exceptions import ConfigurationError, SerializationError

#: Metrics that Pareto analysis can use as objectives.
_PARETO_OBJECTIVES = ("accuracy", "latency_ms", "memory_bytes", "estimated_energy_mj")


@dataclasses.dataclass
class ModelResult:
    """All measurements collected for a single benchmarked model."""

    name: str
    kind: str
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)
    classification: dict[str, Any] = dataclasses.field(default_factory=dict)
    latency: dict[str, Any] = dataclasses.field(default_factory=dict)
    memory: dict[str, Any] = dataclasses.field(default_factory=dict)
    activity: dict[str, Any] | None = None
    energy: dict[str, Any] | None = None
    errors: list[str] = dataclasses.field(default_factory=list)

    # ------------------------------------------------------- summary values
    @property
    def accuracy(self) -> float | None:
        return _maybe_float(self.classification.get("accuracy"))

    @property
    def latency_ms(self) -> float | None:
        return _maybe_float(self.latency.get("mean_ms"))

    @property
    def latency_p95_ms(self) -> float | None:
        return _maybe_float(self.latency.get("p95_ms"))

    @property
    def memory_bytes(self) -> int | None:
        value = self.memory.get("total_bytes")
        return int(value) if value is not None else None

    @property
    def spike_count(self) -> float | None:
        if not self.activity:
            return None
        return _maybe_float(self.activity.get("total_spikes"))

    @property
    def firing_rate(self) -> float | None:
        if not self.activity:
            return None
        return _maybe_float(self.activity.get("firing_rate"))

    @property
    def estimated_energy_mj(self) -> float | None:
        if not self.energy:
            return None
        return _maybe_float(self.energy.get("total_mj"))

    # --------------------------------------------------------- serialisation
    def summary(self) -> dict[str, Any]:
        """Flat summary using the schema keys from the specification."""
        return {
            "accuracy": self.accuracy,
            "latency_ms": self.latency_ms,
            "latency_p95_ms": self.latency_p95_ms,
            "memory_bytes": self.memory_bytes,
            "spike_count": self.spike_count,
            "firing_rate": self.firing_rate,
            "estimated_energy_mj": self.estimated_energy_mj,
        }

    def as_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "kind": self.kind,
            "summary": self.summary(),
            "classification": dict(self.classification),
            "latency": dict(self.latency),
            "memory": dict(self.memory),
            "metadata": dict(self.metadata),
        }
        if self.activity is not None:
            data["activity"] = dict(self.activity)
        if self.energy is not None:
            data["energy"] = dict(self.energy)
        if self.errors:
            data["errors"] = list(self.errors)
        return data

    @classmethod
    def from_dict(cls, name: str, data: Mapping[str, Any]) -> "ModelResult":
        summary = data.get("summary", {})
        classification = dict(data.get("classification", {}))
        latency = dict(data.get("latency", {}))
        memory = dict(data.get("memory", {}))
        if "accuracy" in summary and "accuracy" not in classification:
            classification["accuracy"] = summary["accuracy"]
        if "latency_ms" in summary and "mean_ms" not in latency:
            latency["mean_ms"] = summary["latency_ms"]
        if "memory_bytes" in summary and "total_bytes" not in memory:
            memory["total_bytes"] = summary["memory_bytes"]
        return cls(
            name=name,
            kind=str(data.get("kind", "generic")),
            metadata=dict(data.get("metadata", {})),
            classification=classification,
            latency=latency,
            memory=memory,
            activity=dict(data["activity"]) if data.get("activity") else None,
            energy=dict(data["energy"]) if data.get("energy") else None,
            errors=list(data.get("errors", [])),
        )


class _ModelNames(list):
    """List of model names that is also callable, for ``model_names()`` compat."""

    def __call__(self) -> list[str]:
        return list(self)


@dataclasses.dataclass
class BenchmarkResults:
    """Aggregated results of one benchmark run across all models."""

    experiment: str
    dataset: str
    seed: int
    models: dict[str, ModelResult] = dataclasses.field(default_factory=dict)
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)
    config: dict[str, Any] = dataclasses.field(default_factory=dict)
    version: str = "0.1.0"

    # ------------------------------------------------------------- accessors
    def __getitem__(self, name: str) -> ModelResult:
        try:
            return self.models[name]
        except KeyError as exc:
            raise ConfigurationError(
                f"Model {name!r} not found; available: {sorted(self.models)}"
            ) from exc

    def __iter__(self):
        return iter(self.models.values())

    def __len__(self) -> int:
        return len(self.models)

    @property
    def model_names(self) -> _ModelNames:
        """Model names in insertion order.

        Reads as a list (``results.model_names``) and also remains callable
        (``results.model_names()``) so existing code keeps working.
        """
        return _ModelNames(self.models)

    # ------------------------------------------------------------- compare
    def compare(
        self,
        metrics: Sequence[str] = ("accuracy", "latency_ms", "memory_bytes", "estimated_energy_mj"),
        precision: int = 4,
    ) -> str:
        """Return a formatted table comparing models across ``metrics``.

        Parameters
        ----------
        metrics:
            Any of ``accuracy``, ``latency_ms``, ``latency_p95_ms``,
            ``memory_bytes``, ``spike_count``, ``firing_rate``,
            ``estimated_energy_mj``.
        precision:
            Digits used when formatting floats.
        """
        unknown = [name for name in metrics if name not in _PARETO_OBJECTIVES + (
            "latency_p95_ms",
            "spike_count",
            "firing_rate",
        )]
        if unknown:
            raise ConfigurationError(f"Unknown comparison metric(s): {unknown}")

        rows: list[list[str]] = []
        header = ["model", *metrics]
        for result in self.models.values():
            row = [result.name]
            for metric in metrics:
                value = getattr(result, metric)
                row.append(_format_value(value, precision))
            rows.append(row)

        widths = [max(len(str(item)) for item in column) for column in zip(header, *rows)]
        lines = ["  ".join(cell.ljust(width) for cell, width in zip(header, widths))]
        lines.append("  ".join("-" * width for width in widths))
        for row in rows:
            lines.append("  ".join(cell.ljust(width) for cell, width in zip(row, widths)))
        return "\n".join(lines)

    def to_table(self, metrics: Sequence[str] | None = None) -> list[dict[str, Any]]:
        """Return flat per-model dictionaries suitable for CSV export."""
        chosen = metrics or ("accuracy", "latency_ms", "memory_bytes", "estimated_energy_mj")
        return [{"model": result.name, **{m: getattr(result, m) for m in chosen}} for result in self]

    def rankings(self, metric: str = "accuracy", descending: bool = True) -> list[tuple[str, float]]:
        """Rank models by ``metric`` (missing values are dropped)."""
        pairs = []
        for result in self.models.values():
            value = getattr(result, metric)
            if value is None:
                continue
            pairs.append((result.name, float(value)))
        return sorted(pairs, key=lambda item: item[1], reverse=descending)

    def best(self, metric: str = "accuracy", descending: bool = True) -> str | None:
        ranked = self.rankings(metric, descending=descending)
        return ranked[0][0] if ranked else None

    # --------------------------------------------------------------- export
    def as_dict(self) -> dict[str, Any]:
        """Structured result document, including the specification schema."""
        return {
            "experiment": self.experiment,
            "dataset": self.dataset,
            "seed": self.seed,
            "version": self.version,
            "metadata": dict(self.metadata),
            "config": dict(self.config),
            "models": {name: result.as_dict() for name, result in self.models.items()},
            "summaries": {name: result.summary() for name, result in self.models.items()},
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(_clean(self.as_dict()), indent=indent)

    def export(self, path: str | Path, fmt: str | None = None) -> Path:
        """Write results to ``path`` as JSON or CSV.

        Parameters
        ----------
        path:
            Destination file. Parent directories are created.
        fmt:
            ``"json"`` or ``"csv"``; inferred from the suffix when omitted.
        """
        destination = Path(path)
        chosen = (fmt or destination.suffix.lstrip(".") or "json").lower()
        destination.parent.mkdir(parents=True, exist_ok=True)
        if chosen == "json":
            destination.write_text(self.to_json(), encoding="utf-8")
        elif chosen == "csv":
            destination.write_text(self.to_csv(), encoding="utf-8")
        else:
            raise SerializationError(f"Unsupported export format {chosen!r}; use 'json' or 'csv'")
        if self.config.get("integration_handoff"):
            from neurobench.integrations._bridge import export_handoff

            export_handoff(
                self,
                destination.with_name(destination.stem + ".handoff.json"),
            )
        return destination

    def to_csv(self) -> str:
        """Flat CSV view: one row per model with the schema summary columns."""
        columns = ["model", "accuracy", "latency_ms", "memory_bytes", "spike_count", "estimated_energy_mj"]
        lines = [",".join(columns)]
        for result in self.models.values():
            summary = {"model": result.name, **result.summary()}
            lines.append(",".join(_csv_cell(summary.get(column)) for column in columns))
        return "\n".join(lines) + "\n"

    @classmethod
    def load(cls, path: str | Path) -> "BenchmarkResults":
        """Read a JSON document previously written by :meth:`export`."""
        source = Path(path)
        if not source.exists():
            raise SerializationError(f"Results file not found: {source}")
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SerializationError(f"Invalid results JSON in {source}: {exc}") from exc
        models = {
            name: ModelResult.from_dict(name, data)
            for name, data in payload.get("models", {}).items()
        }
        return cls(
            experiment=payload.get("experiment", "unknown"),
            dataset=payload.get("dataset", "unknown"),
            seed=int(payload.get("seed", 0)),
            models=models,
            metadata=dict(payload.get("metadata", {})),
            config=dict(payload.get("config", {})),
            version=str(payload.get("version", "0.1.0")),
        )

    # --------------------------------------------------------------- pareto
    def pareto_front(
        self,
        x: str = "latency_ms",
        y: str = "accuracy",
        maximize: Sequence[str] = ("accuracy",),
    ) -> list[str]:
        """Return model names on the Pareto frontier for ``x``/``y``.

        A configuration is on the frontier when no other configuration is at
        least as good on every objective and strictly better on one. Lower is
        better for objectives not listed in ``maximize``.
        """
        points: list[tuple[str, float, float]] = []
        for result in self.models.values():
            x_value = getattr(result, x)
            y_value = getattr(result, y)
            if x_value is None or y_value is None:
                continue
            points.append((result.name, float(x_value), float(y_value)))
        if not points:
            return []

        def score(name: str) -> tuple[float, float]:
            for candidate, x_value, y_value in points:
                if candidate == name:
                    return (
                        x_value if x in maximize else -x_value,
                        y_value if y in maximize else -y_value,
                    )
            raise KeyError(name)  # pragma: no cover

        frontier: list[str] = []
        for name, _, _ in points:
            dominated = False
            mine = score(name)
            for other, _, _ in points:
                if other == name:
                    continue
                theirs = score(other)
                better_or_equal = theirs[0] >= mine[0] and theirs[1] >= mine[1]
                strictly_better = theirs[0] > mine[0] or theirs[1] > mine[1]
                if better_or_equal and strictly_better:
                    dominated = True
                    break
            if not dominated:
                frontier.append(name)
        return frontier

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"BenchmarkResults(experiment={self.experiment!r}, models={self.model_names()}, "
            f"seed={self.seed})"
        )


# --------------------------------------------------------------------- utils
def _maybe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _format_value(value: Any, precision: int) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (int,)) and not isinstance(value, bool):
        if value >= 1024 * 1024:
            return f"{value / 2**20:.2f} MiB"
        if value >= 1024:
            return f"{value / 1024:.2f} KiB"
        return str(value)
    if isinstance(value, float):
        if abs(value) >= 1000:
            return f"{value:.2f}"
        return f"{value:.{precision}g}"
    return str(value)


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value).replace(",", ";")


def _clean(value: Any) -> Any:
    """Recursively convert NumPy scalars/arrays into JSON-serialisable types."""
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return _clean(value.tolist())
    if hasattr(value, "item") and callable(getattr(value, "item")):
        try:
            return value.item()
        except Exception:  # pragma: no cover
            return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, float):
            if value != value or value in (float("inf"), float("-inf")):
                return None
        return value
    return str(value)


__all__ = ["BenchmarkResults", "ModelResult"]
