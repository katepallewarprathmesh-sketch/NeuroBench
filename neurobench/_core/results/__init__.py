"""Result aggregation and serialisation."""

from __future__ import annotations

from neurobench._core.results.aggregation import BenchmarkResults, ModelResult
from neurobench._core.results.serialization import read_json, to_json, write_csv, write_json

__all__ = [
    "BenchmarkResults",
    "ModelResult",
    "read_json",
    "to_json",
    "write_csv",
    "write_json",
]
