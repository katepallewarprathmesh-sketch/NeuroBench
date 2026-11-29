"""Internal implementation of the NeuroBench framework.

The ``_core`` namespace is private: the stable public interface lives in
:mod:`neurobench.api` and :mod:`neurobench`. Anything imported from here is
subject to change without notice between minor releases.
"""

from __future__ import annotations

__all__ = ["benchmark", "adapters", "metrics", "energy", "results", "visualization"]
