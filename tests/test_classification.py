"""Unit tests for classification metrics against hand-computed values."""

from __future__ import annotations

import numpy as np
import pytest

from neurobench._core.exceptions import MetricError
from neurobench._core.metrics.classification import (
    accuracy,
    compute_classification_metrics,
    confusion_matrix,
    precision_recall_f1,
    top_k_accuracy,
)


def test_accuracy_perfect_predictions():
    assert accuracy([0, 1, 2, 3], [0, 1, 2, 3]) == 1.0


def test_accuracy_matches_manual_fraction():
    truth = [0, 1, 1, 2, 2, 2]
    pred = [0, 1, 2, 2, 2, 0]
    # matching positions: 0, 1, 3, 4 -> 4 of 6
    assert accuracy(truth, pred) == pytest.approx(4 / 6)


def test_accuracy_rejects_shape_mismatch():
    with pytest.raises(MetricError):
        accuracy([0, 1], [0, 1, 2])


def test_confusion_matrix_rows_are_truth():
    truth = [0, 0, 1, 1]
    pred = [0, 1, 1, 1]
    matrix = confusion_matrix(truth, pred)
    assert matrix.tolist() == [[1, 1], [0, 2]]


def test_precision_recall_f1_macro_known_values():
    # Class 0: tp=1, predicted=1 -> precision 1, recall 1/2, f1 2/3
    # Class 1: tp=2, predicted=3 -> precision 2/3, recall 1, f1 4/5
    precision, recall, f1 = precision_recall_f1([0, 0, 1, 1], [0, 1, 1, 1], average="macro")
    assert precision == pytest.approx((1.0 + 2 / 3) / 2)
    assert recall == pytest.approx((0.5 + 1.0) / 2)
    assert f1 == pytest.approx((2 / 3 + 4 / 5) / 2)


def test_precision_recall_f1_micro_equals_accuracy():
    truth = [0, 1, 2, 1, 0]
    pred = [0, 2, 2, 1, 0]
    precision, recall, f1 = precision_recall_f1(truth, pred, average="micro")
    assert precision == recall == f1 == pytest.approx(accuracy(truth, pred))


def test_weighted_average_weights_by_support():
    truth = [0, 0, 0, 1]
    pred = [0, 0, 1, 1]
    _, _, f1 = precision_recall_f1(truth, pred, average="weighted")
    # class 0 f1 = 2*(1*2/3)/(1+2/3), class 1 f1 = 2*(1/2*1)/(1/2+1)
    class0 = 2 * (1 * (2 / 3)) / (1 + 2 / 3)
    class1 = 2 * (0.5 * 1) / (0.5 + 1)
    assert f1 == pytest.approx(0.75 * class0 + 0.25 * class1)


def test_unknown_average_raises():
    with pytest.raises(MetricError):
        precision_recall_f1([0, 1], [0, 1], average="median")


def test_top_k_accuracy():
    scores = np.array([[0.9, 0.05, 0.05], [0.1, 0.1, 0.8], [0.4, 0.35, 0.25]])
    assert top_k_accuracy([0, 2, 2], scores, k=1) == pytest.approx(2 / 3)
    assert top_k_accuracy([0, 2, 2], scores, k=3) == 1.0


def test_top_k_rejects_invalid_k():
    with pytest.raises(MetricError):
        top_k_accuracy([0], np.zeros((1, 3)), k=4)


def test_degenerate_class_does_not_crash():
    # A model that predicts a single class must still yield metrics.
    truth = [0, 1, 2]
    pred = [0, 0, 0]
    precision, recall, f1 = precision_recall_f1(truth, pred)
    assert 0.0 <= precision <= 1.0
    assert 0.0 <= recall <= 1.0
    assert 0.0 <= f1 <= 1.0


def test_compute_bundle_contains_expected_keys():
    bundle = compute_classification_metrics(
        [0, 1, 2, 3], [0, 1, 2, 2], scores=np.eye(4), top_k=2
    )
    for key in ("accuracy", "precision", "recall", "f1", "confusion_matrix", "samples"):
        assert key in bundle
    assert bundle["samples"] == 4
    assert "top_2_accuracy" in bundle
    assert len(bundle["confusion_matrix"]) == 4


def test_logits_are_accepted_as_predictions():
    logits = np.array([[0.1, 0.9], [0.8, 0.2]])
    assert accuracy([1, 0], logits) == 1.0
