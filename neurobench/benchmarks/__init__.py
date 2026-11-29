"""Reference models and benchmark suites shipped with NeuroBench.

The package provides small ANN/SNN reference models used to validate the
framework end-to-end, plus named suites that can be launched from the
``experiments/`` scripts or the ``python -m neurobench.benchmarks`` entry point.

These models intentionally depend only on PyTorch so the suites run on any
CPU-only machine.
"""

from __future__ import annotations

from neurobench.benchmarks.suites import (
    ann_vs_snn,
    encoding_comparison,
    precision_study,
    register_suites,
    suite_registry,
)

__all__ = [
    "ann_vs_snn",
    "encoding_comparison",
    "precision_study",
    "register_suites",
    "suite_registry",
]
