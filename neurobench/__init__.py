"""Package initialiser for the NeuroBench benchmarking framework."""

from __future__ import annotations

from neurobench._core.adapters.base import ModelAdapter

__version__ = "0.1.0"

__all__ = [
    "Benchmark",
    "BenchmarkConfig",
    "BenchmarkResults",
    "ModelAdapter",
    "plot_all",
    "__version__",
]


def __getattr__(name: str):
    """Defer the public API import to avoid circular imports at package load."""
    if name in {"Benchmark", "BenchmarkConfig", "BenchmarkResults", "plot_all"}:
        from neurobench import api as _api

        value = getattr(_api, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'neurobench' has no attribute {name!r}")
