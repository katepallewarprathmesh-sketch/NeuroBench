"""Regression tests for the reference LIF neuron used by the benchmark suites."""

from __future__ import annotations

import torch

from neurobench.benchmarks.models import LIFLayer, surrogate_spike


def test_membrane_decays_without_input():
    layer = LIFLayer(2, beta=0.5, threshold=10.0)
    layer.reset_state()
    layer(torch.ones(1, 2))  # membrane -> 1.0
    layer(torch.zeros(1, 2))  # membrane -> 0.5
    assert torch.allclose(layer.membrane, torch.full((1, 2), 0.5))


def test_spike_emitted_at_threshold_and_reset():
    layer = LIFLayer(1, beta=0.0, threshold=1.0)
    layer.reset_state()
    spikes = layer(torch.ones(1, 1))
    assert float(spikes.sum()) == 1.0
    assert torch.allclose(layer.membrane, torch.zeros(1, 1))


def test_no_spike_below_threshold():
    layer = LIFLayer(1, beta=0.0, threshold=1.0)
    layer.reset_state()
    spikes = layer(torch.full((1, 1), 0.99))
    assert float(spikes.sum()) == 0.0


def test_reset_returns_state_to_zero():
    layer = LIFLayer(3)
    layer(torch.randn(2, 3))
    layer.reset_state()
    assert layer.membrane is None


def test_surrogate_gradient_is_nonzero_around_threshold():
    membrane = torch.full((2,), 1.0, requires_grad=True)
    spikes = surrogate_spike(membrane, threshold=1.0)
    spikes.sum().backward()
    assert membrane.grad is not None
    assert torch.all(membrane.grad > 0)


def test_surrogate_is_heaviside_forward():
    values = torch.tensor([0.2, 1.0, 1.8])
    assert surrogate_spike(values).detach().tolist() == [0.0, 1.0, 1.0]
