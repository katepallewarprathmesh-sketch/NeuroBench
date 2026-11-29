"""Shared pytest fixtures for the NeuroBench test-suite."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from neurobench import BenchmarkConfig
from neurobench.benchmarks.models import ReferenceANN, ReferenceSNN, make_batches
from neurobench._core.benchmark.configuration import TimingConfig


@pytest.fixture(autouse=True)
def _deterministic() -> None:
    """Reset every RNG before each test so results are repeatable."""
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)


@pytest.fixture
def toy_tensors():
    """320 samples, 32 inputs, 5 classes as tensors."""
    torch.manual_seed(0)
    inputs = torch.randn(320, 32)
    targets = torch.randint(0, 5, (320,))
    return inputs, targets


@pytest.fixture
def toy_batches(toy_tensors):
    inputs, targets = toy_tensors
    return make_batches(inputs, targets, batch_size=32)


@pytest.fixture
def fast_config() -> BenchmarkConfig:
    """Benchmark configuration with minimal timing overhead for tests."""
    config = BenchmarkConfig(
        experiment="test_experiment",
        dataset_name="toy",
        seed=7,
        timing=TimingConfig(warmup_iterations=1, repetitions=3),
    )
    return config.validate()


@pytest.fixture
def ann_model() -> ReferenceANN:
    return ReferenceANN(input_size=32, hidden_size=16, classes=5)


@pytest.fixture
def snn_model() -> ReferenceSNN:
    model = ReferenceSNN(input_size=32, hidden_size=16, classes=5, timesteps=8)
    model.eval()
    return model


@pytest.fixture
def deterministic_ann():
    """A tiny linear model whose logits are fully determined by the labels.

    Used by integration tests that need a high, stable accuracy without training.
    """

    class Oracle(torch.nn.Module):
        def __init__(self, classes: int = 5) -> None:
            super().__init__()
            self.classes = classes
            self.bias = torch.nn.Parameter(torch.zeros(classes))

        def forward(self, inputs):
            # Encode the first coordinate magnitude into a stable class choice.
            magnitude = inputs.abs().mean(dim=1, keepdim=True)
            logits = magnitude * torch.arange(
                1, self.classes + 1, dtype=inputs.dtype, device=inputs.device
            )
            return logits + self.bias

    return Oracle()
