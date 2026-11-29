"""Optional-dependency guards shared by the integration bridges.

NeuroBench must import cleanly on a machine where none of the sibling
neuro* projects are installed. Every bridge resolves its dependency lazily and
raises :class:`IntegrationUnavailable` with the exact install command instead of
propagating a raw ``ImportError``.
"""

from __future__ import annotations

import dataclasses
import importlib
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable, Sequence

from neurobench._core.exceptions import NeuroBenchError

#: Install hints for each supported sibling project.
INSTALL_HINTS: dict[str, str] = {
    "neuroaudio": (
        "pip install \"neuroaudio @ git+https://github.com/katepallewarprathmesh-sketch/NeuroAudio\""
        "  # or: pip install -e /path/to/NeuroAudio"
    ),
    "sensor2spike": (
        "pip install \"sensor2spike @ git+https://github.com/katepallewarprathmesh-sketch/sensor2spike\""
    ),
    "spikeforge": (
        "pip install \"spikeforge @ git+https://github.com/katepallewarprathmesh-sketch/SpikeForge\""
    ),
}

#: Package name -> module import name (when they differ).
_MODULE_NAMES = {"neuroaudio": "neuroaudio", "sensor2spike": "sensor2spike", "spikeforge": "spikeforge"}


class IntegrationUnavailable(NeuroBenchError, ImportError):
    """Raised when a sibling project required by a bridge is not importable."""

    def __init__(self, package: str, *, detail: str | None = None) -> None:
        self.package = package
        hint = INSTALL_HINTS.get(package, f"pip install {package}")
        message = (
            f"The {package!r} integration requires the {package} package, which is not "
            f"importable in this environment.\nInstall it with:\n  {hint}"
        )
        if detail:
            message = f"{message}\nOriginal error: {detail}"
        super().__init__(message)


@dataclasses.dataclass(frozen=True)
class IntegrationStatus:
    """Importability and provenance of one sibling project."""

    name: str
    available: bool
    version: str | None
    module_path: str | None
    install_hint: str
    detail: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def import_sibling(package: str) -> ModuleType:
    """Import a sibling project, translating failure into an actionable error."""
    module_name = _MODULE_NAMES.get(package, package.replace("-", "_"))
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:  # missing package or one of its optional deps
        raise IntegrationUnavailable(package, detail=str(exc)) from exc


def try_import_sibling(package: str) -> ModuleType | None:
    """Import a sibling project, returning ``None`` when it is unavailable."""
    try:
        return import_sibling(package)
    except IntegrationUnavailable:
        return None


def inspect_integration(package: str) -> IntegrationStatus:
    """Report whether ``package`` is importable, with version and path."""
    module_name = _MODULE_NAMES.get(package, package.replace("-", "_"))
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        return IntegrationStatus(
            name=package,
            available=False,
            version=None,
            module_path=None,
            install_hint=INSTALL_HINTS.get(package, f"pip install {package}"),
            detail=str(exc),
        )
    version = getattr(module, "__version__", None)
    if version is None:
        version = _installed_version(package)
    return IntegrationStatus(
        name=package,
        available=True,
        version=str(version) if version else None,
        module_path=str(getattr(module, "__file__", "") or "") or None,
        install_hint=INSTALL_HINTS.get(package, f"pip install {package}"),
    )


def _installed_version(distribution: str) -> str | None:
    try:  # pragma: no cover - importlib.metadata availability varies
        from importlib import metadata

        return metadata.version(distribution)
    except Exception:
        return None


def ensure_local_checkout(package: str, checkout: str | Path | None) -> None:
    """Make an uninstalled source checkout importable (useful for examples)."""
    if checkout is None:
        return
    root = Path(checkout).expanduser().resolve()
    candidates = [root, root / "src"]
    for candidate in candidates:
        if candidate.is_dir() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
    del package  # documented argument, nothing else to do


def describe_dependencies(packages: Iterable[str] | None = None) -> dict[str, IntegrationStatus]:
    """Return the availability report for all (or selected) integrations."""
    names: Sequence[str] = tuple(packages) if packages else tuple(INSTALL_HINTS)
    return {name: inspect_integration(name) for name in names}


__all__ = [
    "INSTALL_HINTS",
    "IntegrationStatus",
    "IntegrationUnavailable",
    "describe_dependencies",
    "ensure_local_checkout",
    "import_sibling",
    "inspect_integration",
    "try_import_sibling",
]
