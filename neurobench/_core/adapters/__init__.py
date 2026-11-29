"""Model adapter layer.

Adapters isolate every framework-specific detail (tensor moves, SNN time-loop
unrolling, spike collection) from the benchmark engine. Two adapters ship with
the initial release, :class:`~neurobench._core.adapters.ann.ANNAdapter` and
:class:`~neurobench._core.adapters.snn.SNNAdapter`, built on top of the
:class:`~neurobench._core.adapters.base.ModelAdapter` contract.
"""

from __future__ import annotations

from neurobench._core.adapters.ann import ANNAdapter
from neurobench._core.adapters.base import (
    AdapterMetadata,
    InferenceOutput,
    ModelAdapter,
)
from neurobench._core.adapters.snn import SNNAdapter

__all__ = [
    "ANNAdapter",
    "AdapterMetadata",
    "InferenceOutput",
    "ModelAdapter",
    "SNNAdapter",
    "auto_adapter",
    "wrap",
]


def __getattr__(name: str):
    if name in {"auto_adapter", "wrap"}:
        from neurobench._core.adapters import factory as _factory

        value = getattr(_factory, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'neurobench._core.adapters' has no attribute {name!r}")
