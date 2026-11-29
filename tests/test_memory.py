"""Unit tests for memory accounting boundaries."""

from __future__ import annotations

import torch

from neurobench._core.metrics.memory import (
    MemoryMeasurement,
    activation_bytes_from_shapes,
    estimate_state_bytes,
    measure_memory,
    parameter_bytes,
)


class TorchModel(torch.nn.Module):
    def __init__(self, sizes=(8, 16, 4)) -> None:
        super().__init__()
        self.a = torch.nn.Linear(sizes[0], sizes[1])
        self.b = torch.nn.Linear(sizes[1], sizes[2])

    def forward(self, inputs):  # pragma: no cover - not used in tests
        return self.b(self.a(inputs))


def test_parameter_bytes_matches_manual_count():
    model = TorchModel()
    # (8*16 + 16) + (16*4 + 4) = 144 + 68 = 212 parameters, float32
    assert parameter_bytes(model) == 212 * 4


def test_measure_memory_keeps_state_separate_from_parameters():
    model = TorchModel()
    measurement = measure_memory(model, state_bytes=1024)
    assert measurement.parameter_bytes == 212 * 4
    assert measurement.state_bytes == 1024
    assert measurement.total_bytes == 212 * 4 + 1024


def test_total_bytes_never_conflates_checkpoint_and_peak():
    measurement = MemoryMeasurement(
        parameter_bytes=100,
        state_bytes=20,
        peak_process_bytes=10_000,
        peak_accelerator_bytes=None,
    )
    assert measurement.total_bytes == 120
    data = measurement.as_dict()
    assert data["peak_process_bytes"] == 10_000
    assert data["parameter_bytes"] == 100


def test_activation_bytes_uses_dtype_size():
    shapes = [(2, 3, 4), (2, 5)]
    assert activation_bytes_from_shapes(shapes, dtype="float32") == (24 + 10) * 4
    assert activation_bytes_from_shapes(shapes, dtype="float16") == (24 + 10) * 2


def test_estimate_state_bytes_from_metadata_mapping():
    metadata = {"dtype": "float32", "extra": {"neurons": 100}}
    assert estimate_state_bytes(metadata) == 100 * 2 * 4


class FakeMetadata:
    def __init__(self, state_bytes: int) -> None:
        self.state_bytes = state_bytes


def test_estimate_state_bytes_prefers_adapter_metadata():
    assert estimate_state_bytes(FakeMetadata(777)) == 777


def test_measure_memory_without_model_reports_zero_parameters():
    measurement = measure_memory(None, state_bytes=64)
    assert measurement.parameter_bytes == 0
    assert measurement.state_bytes == 64
