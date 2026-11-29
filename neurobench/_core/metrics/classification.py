"""Classification quality metrics.

All functions accept 1-D integer arrays of ground-truth and predicted labels and
are implemented independently of scikit-learn so results stay auditable.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np

from neurobench._core.exceptions import MetricError


def _as_labels(values: Any, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim > 1:
        array = array.argmax(axis=-1)
    array = array.reshape(-1)
    if array.size and not np.issubdtype(array.dtype, np.integer):
        array = array.astype(np.int64)
    if name == "y_true" and array.size == 0:
        raise MetricError("classification metrics require at least one sample")
    return array


def accuracy(y_true: Iterable[int], y_pred: Iterable[int]) -> float:
    """Fraction of predictions matching the ground truth."""
    truth = _as_labels(y_true, "y_true")
    pred = _as_labels(y_pred, "y_pred")
    if truth.shape != pred.shape:
        raise MetricError(f"Shape mismatch: y_true {truth.shape} vs y_pred {pred.shape}")
    return float(np.mean(truth == pred))


def top_k_accuracy(y_true: Iterable[int], scores: Any, k: int = 5) -> float:
    """Fraction of samples whose true class appears in the top ``k`` scores."""
    truth = _as_labels(y_true, "y_true")
    matrix = np.asarray(scores)
    if matrix.ndim != 2:
        raise MetricError("top_k_accuracy expects a 2-D score matrix")
    if not 1 <= k <= matrix.shape[1]:
        raise MetricError(f"k={k} outside the valid range [1, {matrix.shape[1]}]")
    top = np.argsort(matrix, axis=-1)[:, -k:]
    return float(np.mean([label in row for label, row in zip(truth, top)]))


def confusion_matrix(
    y_true: Iterable[int], y_pred: Iterable[int], labels: Sequence[int] | None = None
) -> np.ndarray:
    """Return the confusion matrix with rows as truth and columns as predictions."""
    truth = _as_labels(y_true, "y_true")
    pred = _as_labels(y_pred, "y_pred")
    if truth.shape != pred.shape:
        raise MetricError(f"Shape mismatch: y_true {truth.shape} vs y_pred {pred.shape}")
    if labels is None:
        labels = list(range(int(max(truth.max(), pred.max())) + 1))
    index = {label: position for position, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for true_label, pred_label in zip(truth, pred):
        if int(true_label) in index and int(pred_label) in index:
            matrix[index[int(true_label)], index[int(pred_label)]] += 1
    return matrix


def _per_class_rates(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Derive precision, recall and F1 per class from a confusion matrix.

    Classes without support and without predictions contribute zero rather than
    raising, so degenerate models do not crash the benchmark.
    """
    tp = np.diag(matrix).astype(np.float64)
    predicted = matrix.sum(axis=0).astype(np.float64)
    actual = matrix.sum(axis=1).astype(np.float64)

    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    denominator = precision + recall
    f1 = np.divide(2 * precision * recall, denominator, out=np.zeros_like(tp), where=denominator > 0)
    return precision, recall, f1


def precision_recall_f1(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    average: str = "macro",
) -> tuple[float, float, float]:
    """Precision, recall and F1 with ``"macro"``, ``"micro"`` or ``"weighted"`` averaging."""
    truth = _as_labels(y_true, "y_true")
    pred = _as_labels(y_pred, "y_pred")
    matrix = confusion_matrix(truth, pred)
    precision, recall, f1 = _per_class_rates(matrix)

    if average == "macro":
        return float(precision.mean()), float(recall.mean()), float(f1.mean())
    if average == "micro":
        correct = float(np.trace(matrix))
        total = float(matrix.sum())
        score = correct / total if total else 0.0
        return score, score, score
    if average == "weighted":
        support = matrix.sum(axis=1).astype(np.float64)
        total = support.sum()
        if total == 0:
            return 0.0, 0.0, 0.0
        weights = support / total
        return (
            float(np.dot(precision, weights)),
            float(np.dot(recall, weights)),
            float(np.dot(f1, weights)),
        )
    raise MetricError(f"Unknown averaging mode {average!r}; expected macro, micro or weighted")


def compute_classification_metrics(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    *,
    scores: Any | None = None,
    average: str = "macro",
    top_k: int = 5,
) -> dict[str, Any]:
    """Compute the complete classification metric bundle for one model.

    Parameters
    ----------
    y_true, y_pred:
        Ground-truth and predicted labels.
    scores:
        Optional score matrix (e.g. logits) enabling top-k accuracy.
    average:
        Averaging mode for precision/recall/F1.
    top_k:
        ``k`` for top-k accuracy when ``scores`` is supplied.
    """
    truth = _as_labels(y_true, "y_true")
    pred = _as_labels(y_pred, "y_pred")
    precision, recall, f1 = precision_recall_f1(truth, pred, average=average)
    matrix = confusion_matrix(truth, pred)
    result: dict[str, Any] = {
        "accuracy": accuracy(truth, pred),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "averaging": average,
        "samples": int(truth.size),
        "confusion_matrix": matrix.tolist(),
    }
    if scores is not None:
        matrix_scores = np.asarray(scores)
        if matrix_scores.ndim == 2 and matrix_scores.shape[0] == truth.size:
            if 1 <= top_k <= matrix_scores.shape[1]:
                result[f"top_{top_k}_accuracy"] = top_k_accuracy(truth, matrix_scores, k=top_k)
    return result


__all__ = [
    "accuracy",
    "compute_classification_metrics",
    "confusion_matrix",
    "precision_recall_f1",
    "top_k_accuracy",
]
