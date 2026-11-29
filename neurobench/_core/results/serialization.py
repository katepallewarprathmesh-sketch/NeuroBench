"""Low-level JSON/CSV helpers shared by results and configuration exports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from neurobench._core.exceptions import SerializationError


def to_json(payload: Any, *, indent: int = 2) -> str:
    """Serialise ``payload`` to JSON, converting NumPy types along the way."""
    try:
        return json.dumps(_normalise(payload), indent=indent)
    except TypeError as exc:  # pragma: no cover - defensive
        raise SerializationError(f"Payload is not JSON serialisable: {exc}") from exc


def write_json(path: str | Path, payload: Any, *, indent: int = 2) -> Path:
    """Write ``payload`` to ``path`` as JSON."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(to_json(payload, indent=indent), encoding="utf-8")
    return destination


def read_json(path: str | Path) -> Any:
    """Read JSON from ``path``."""
    source = Path(path)
    if not source.exists():
        raise SerializationError(f"File not found: {source}")
    try:
        return json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SerializationError(f"Invalid JSON in {source}: {exc}") from exc


def write_csv(path: str | Path, rows: Iterable[Mapping[str, Any]], columns: list[str] | None = None) -> Path:
    """Write rows of mappings to a CSV file."""
    rows = list(rows)
    if not rows:
        raise SerializationError("Cannot write an empty CSV")
    header = columns or list(rows[0].keys())
    lines = [",".join(header)]
    for row in rows:
        lines.append(",".join(_cell(row.get(column)) for column in header))
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value).replace(",", ";")


def _normalise(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _normalise(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_normalise(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return _normalise(value.tolist())
    if hasattr(value, "item") and callable(getattr(value, "item")):
        try:
            return value.item()
        except Exception:  # pragma: no cover
            return str(value)
    if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
        return None
    return value


__all__ = ["read_json", "to_json", "write_csv", "write_json"]
