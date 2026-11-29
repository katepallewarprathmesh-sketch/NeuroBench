"""Normalisation of user supplied evaluation data into reproducible batches."""

from __future__ import annotations

import dataclasses
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np

from neurobench._core.exceptions import ConfigurationError

#: Keys accepted for the input half of a batch mapping.
_INPUT_KEYS = ("inputs", "input", "x", "features", "data")
#: Keys accepted for the target half of a batch mapping.
_TARGET_KEYS = ("targets", "target", "y", "labels", "label")


@dataclasses.dataclass
class Batch:
    """A single evaluation batch."""

    inputs: Any
    targets: Any

    def __len__(self) -> int:
        return int(self.targets.shape[0] if hasattr(self.targets, "shape") else len(self.targets))


def _first_matching(mapping: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in mapping:
            return mapping[key]
    raise ConfigurationError(
        f"Batch mapping must contain one of {list(keys)}; received keys {list(mapping)}"
    )


def normalise_batch(batch: Any) -> Batch:
    """Convert one batch in any supported representation into a :class:`Batch`."""
    if isinstance(batch, Batch):
        return batch
    if isinstance(batch, Mapping):
        return Batch(_first_matching(batch, _INPUT_KEYS), _first_matching(batch, _TARGET_KEYS))
    if isinstance(batch, (tuple, list)) and len(batch) == 2:
        return Batch(batch[0], batch[1])
    inputs = getattr(batch, "inputs", None)
    targets = getattr(batch, "targets", None)
    if inputs is not None and targets is not None:
        return Batch(inputs, targets)
    raise ConfigurationError(
        f"Unsupported batch type {type(batch).__name__}; expected (inputs, targets), "
        "a mapping with 'inputs'/'targets', or a Batch instance."
    )


def _slice(value: Any, start: int, stop: int) -> Any:
    """Slice tensors/arrays/lists without materialising copies we cannot avoid."""
    if hasattr(value, "__getitem__"):
        return value[start:stop]
    raise ConfigurationError(f"Cannot slice values of type {type(value).__name__}")


def _concatenate(values: Sequence[Any]) -> Any:
    """Concatenate batches along the leading dimension when possible."""
    first = values[0]
    if isinstance(first, np.ndarray):
        return np.concatenate(values, axis=0)
    try:  # torch tensors
        import torch

        if isinstance(first, torch.Tensor):
            return torch.cat(list(values), dim=0)
    except Exception:  # pragma: no cover - torch missing
        pass
    if isinstance(first, (list, tuple)):
        merged: list[Any] = []
        for value in values:
            merged.extend(list(value))
        return merged
    raise ConfigurationError(
        f"Cannot concatenate batches of type {type(first).__name__} to apply batch_size."
    )


class EvaluationData:
    """An ordered collection of evaluation batches with reproducibility helpers.

    Parameters
    ----------
    dataset:
        One of:

        * ``(inputs, targets)`` tuple or ``{"inputs": ..., "targets": ...}``
          mapping describing the full dataset,
        * a list of batches, each a ``(inputs, targets)`` pair, a mapping or a
          :class:`Batch`,
        * an iterable yielding such batches,
        * an object exposing ``__getitem__`` and ``__len__`` (batched dataset).
    batch_size:
        Optional override that re-batches the materialised dataset.
    shuffle:
        Shuffle the batch order with a fixed seed (disabled by default to keep
        latency measurements deterministic).
    seed:
        Seed used if ``shuffle`` is enabled.
    """

    def __init__(
        self,
        dataset: Any,
        *,
        batch_size: int | None = None,
        shuffle: bool = False,
        seed: int = 0,
    ) -> None:
        self._batches = self._materialise(dataset)
        if not self._batches:
            raise ConfigurationError("Evaluation dataset is empty")
        if batch_size is not None:
            self._batches = self._rebatch(self._batches, batch_size)
        if shuffle:
            rng = np.random.default_rng(seed)
            order = rng.permutation(len(self._batches))
            self._batches = [self._batches[i] for i in order]

    # ------------------------------------------------------------- builders
    def _materialise(self, dataset: Any) -> list[Batch]:
        if dataset is None:
            raise ConfigurationError("A dataset is required for benchmarking")
        if isinstance(dataset, EvaluationData):  # pragma: no cover - defensive
            return list(dataset._batches)
        if isinstance(dataset, (tuple, list)) and len(dataset) == 2 and self._is_pair(dataset):
            return [normalise_batch(dataset)]
        if isinstance(dataset, Mapping):
            return [normalise_batch(dataset)]
        if isinstance(dataset, (list, tuple)):
            return [normalise_batch(batch) for batch in dataset]
        if isinstance(dataset, Iterable) and not hasattr(dataset, "__len__"):
            batches = [normalise_batch(batch) for batch in dataset]
            if not batches:
                raise ConfigurationError("Evaluation dataset iterable produced no batches")
            return batches
        if hasattr(dataset, "__len__") and hasattr(dataset, "__getitem__"):
            batches = []
            for index in range(len(dataset)):
                batches.append(normalise_batch(dataset[index]))
            if not batches:
                raise ConfigurationError("Evaluation dataset is empty")
            return batches
        raise ConfigurationError(
            f"Unsupported dataset type {type(dataset).__name__}; pass (inputs, targets), "
            "a list of batches, or an indexable dataset of batches."
        )

    @staticmethod
    def _is_pair(dataset: Sequence[Any]) -> bool:
        """Distinguish ``(inputs, targets)`` from ``[batch1, batch2]``.

        A pair is assumed when both elements expose a leading dimension and
        that dimension matches, which is how ``(features, labels)`` presents
        itself. Lists of exactly two batches are handled by wrapping them in a
        :class:`Batch`-compatible tuple only if their shapes disagree.
        """
        first, second = dataset
        first_len = _leading_length(first)
        second_len = _leading_length(second)
        if first_len is None:
            return False
        if second_len is None:
            return True  # labels are a plain list
        return first_len == second_len and not _looks_like_batch(second)

    def _rebatch(self, batches: list[Batch], batch_size: int) -> list[Batch]:
        if batch_size <= 0:
            raise ConfigurationError("batch_size must be positive")
        inputs = _concatenate([batch.inputs for batch in batches])
        targets = _concatenate([batch.targets for batch in batches])
        total = _leading_length(inputs) or 0
        return [
            Batch(_slice(inputs, start, min(start + batch_size, total)), _slice(targets, start, min(start + batch_size, total)))
            for start in range(0, total, batch_size)
        ]

    # ------------------------------------------------------------ accessors
    @property
    def batches(self) -> list[Batch]:
        return list(self._batches)

    @property
    def num_batches(self) -> int:
        return len(self._batches)

    @property
    def num_samples(self) -> int:
        return sum(len(batch) for batch in self._batches)

    @property
    def input_shape(self) -> tuple[int, ...] | None:
        shape = getattr(self._batches[0].inputs, "shape", None)
        if shape is None:
            try:
                shape = np.asarray(self._batches[0].inputs).shape
            except Exception:  # pragma: no cover - exotic input
                return None
        return tuple(int(dim) for dim in shape[1:])

    def targets(self) -> np.ndarray:
        """Return all targets concatenated into a single 1-D array."""
        values = [np.asarray(_to_numpy(batch.targets)).reshape(-1) for batch in self._batches]
        return np.concatenate(values) if values else np.empty(0, dtype=np.int64)

    @property
    def num_classes(self) -> int:
        targets = self.targets()
        if targets.size == 0:
            return 0
        return int(np.max(targets)) + 1

    def representative_batch(self) -> Batch:
        """Return the batch used for latency and memory measurements."""
        return self._batches[0]

    def __iter__(self) -> Iterator[Batch]:
        return iter(self._batches)

    def __len__(self) -> int:
        return len(self._batches)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"EvaluationData(batches={self.num_batches}, samples={self.num_samples}, "
            f"input_shape={self.input_shape})"
        )


def _looks_like_batch(value: Any) -> bool:
    if isinstance(value, Batch):
        return True
    if isinstance(value, Mapping):
        return any(key in value for key in _TARGET_KEYS)
    return isinstance(value, (tuple, list)) and len(value) == 2


def _leading_length(value: Any) -> int | None:
    shape = getattr(value, "shape", None)
    if shape is not None and len(shape) > 0:
        return int(shape[0])
    if isinstance(value, (list, tuple)):
        return len(value)
    return None


def _to_numpy(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


__all__ = ["Batch", "EvaluationData", "normalise_batch"]
