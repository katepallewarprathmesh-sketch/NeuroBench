"""Registries for pluggable adapters, metrics and energy profiles.

The registry pattern keeps the framework extensible without editing the engine:
third-party code registers a factory under a name and users select that name in
their benchmark configuration.
"""

from __future__ import annotations

from typing import Any, Callable, Generic, Iterator, TypeVar

from neurobench._core.exceptions import ConfigurationError

T = TypeVar("T")


class Registry(Generic[T]):
    """A tiny name -> factory registry with duplicate protection."""

    def __init__(self, label: str) -> None:
        self.label = label
        self._items: dict[str, T] = {}

    # ------------------------------------------------------------- mutation
    def register(self, name: str, item: T, *, overwrite: bool = False) -> T:
        """Register ``item`` under ``name``.

        Parameters
        ----------
        name:
            Lookup key.
        item:
            Factory, class or callable to store.
        overwrite:
            Replace an existing entry instead of raising.
        """
        if not name:
            raise ConfigurationError(f"{self.label} registry requires a non-empty name")
        if name in self._items and not overwrite:
            raise ConfigurationError(
                f"{self.label} {name!r} is already registered; pass overwrite=True to replace it"
            )
        self._items[name] = item
        return item

    def unregister(self, name: str) -> None:
        self._items.pop(name, None)

    def clear(self) -> None:
        self._items.clear()

    # --------------------------------------------------------------- access
    def get(self, name: str) -> T:
        try:
            return self._items[name]
        except KeyError as exc:
            raise ConfigurationError(
                f"{self.label} {name!r} is not registered. Available: {sorted(self._items)}"
            ) from exc

    def create(self, name: str, *args: Any, **kwargs: Any) -> Any:
        """Instantiate the registered factory with ``*args``/``**kwargs``."""
        factory: Callable[..., Any] = self.get(name)  # type: ignore[assignment]
        return factory(*args, **kwargs)

    def names(self) -> list[str]:
        return sorted(self._items)

    def __contains__(self, name: object) -> bool:
        return name in self._items

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._items))

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Registry({self.label!r}, entries={self.names()})"


#: Registered model adapter factories (name -> adapter class).
adapter_registry: Registry[type] = Registry("adapter")
#: Registered metric callables (name -> callable).
metric_registry: Registry[Callable[..., Any]] = Registry("metric")
#: Registered energy profiles (name -> profile factory).
energy_profile_registry: Registry[Callable[..., Any]] = Registry("energy profile")


def _register_builtins() -> None:
    """Populate the registries with the built-in implementations."""
    from neurobench._core.adapters.ann import ANNAdapter
    from neurobench._core.adapters.snn import SNNAdapter

    if "ann" not in adapter_registry:
        adapter_registry.register("ann", ANNAdapter)
    if "snn" not in adapter_registry:
        adapter_registry.register("snn", SNNAdapter)

    from neurobench._core.energy import profiles

    for name, factory in profiles.BUILTIN_PROFILES.items():
        if name not in energy_profile_registry:
            energy_profile_registry.register(name, factory)


_register_builtins()

__all__ = [
    "Registry",
    "adapter_registry",
    "metric_registry",
    "energy_profile_registry",
]
