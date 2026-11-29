"""Exception hierarchy used across NeuroBench.

All framework errors derive from :class:`NeuroBenchError` so callers can catch a
single base type when running automated experiments.
"""

from __future__ import annotations


class NeuroBenchError(Exception):
    """Base class for every error raised by NeuroBench."""


class ConfigurationError(NeuroBenchError, ValueError):
    """Raised when a benchmark configuration is malformed or inconsistent."""


class AdapterError(NeuroBenchError, RuntimeError):
    """Raised when a model adapter cannot execute or decode a model."""


class MetricError(NeuroBenchError, RuntimeError):
    """Raised when a metric cannot be computed from the supplied data."""


class EnergyEstimationError(NeuroBenchError, RuntimeError):
    """Raised when an energy estimate cannot be produced."""


class SerializationError(NeuroBenchError, RuntimeError):
    """Raised when a result document cannot be written or read."""


class VisualizationError(NeuroBenchError, RuntimeError):
    """Raised when a figure cannot be produced."""


class BenchmarkExecutionError(NeuroBenchError, RuntimeError):
    """Raised when the benchmark engine cannot complete a run."""
