"""Unit tests for spike activity metrics on synthetic spike trains."""

from __future__ import annotations

import numpy as np
import pytest

from neurobench._core.exceptions import MetricError
from neurobench._core.metrics.activity import (
    compute_activity_metrics,
    firing_rate,
    neuron_updates,
    spike_density,
    spikes_per_neuron,
    synaptic_operations,
    temporal_activity,
    total_spikes,
)


@pytest.fixture
def spike_train():
    """3 timesteps x 2 samples x 4 neurons with a known spike count."""
    spikes = np.zeros((3, 2, 4), dtype=np.float32)
    spikes[0, 0, 0] = 1  # 1 spike
    spikes[1, 0, 0] = 1
    spikes[1, 1, 3] = 1
    spikes[2, 1, 1] = 1
    spikes[2, 1, 2] = 1  # total 5 spikes
    return spikes


def test_total_spikes_counts_every_event(spike_train):
    assert total_spikes(spike_train) == 5


def test_spike_density_matches_definition(spike_train):
    assert spike_density(spike_train) == pytest.approx(5 / (3 * 2 * 4))


def test_spikes_per_neuron_uses_batch_sum(spike_train):
    per_neuron = spike_train.sum(axis=(0, 1))  # [2, 1, 1, 1]
    assert spikes_per_neuron(spike_train) == pytest.approx(per_neuron.mean())


def test_firing_rate_per_timestep_definition(spike_train):
    # 5 spikes over 3 timesteps * 2 samples * 4 neurons
    assert firing_rate(spike_train) == pytest.approx(5 / 24)


def test_firing_rate_with_physical_timestep(spike_train):
    # 5 spikes / (2 samples * 4 neurons * 3 * 0.001 s) = 208.33 Hz
    assert firing_rate(spike_train, timestep=1e-3) == pytest.approx(5 / (2 * 4 * 3e-3))


def test_neuron_updates_multiplies_population_by_time(spike_train):
    assert neuron_updates(spike_train) == 3 * 2 * 4
    assert neuron_updates(3, batch=2, neurons=4) == 24


def test_synaptic_operations_scale_by_fanout(spike_train):
    assert synaptic_operations(spike_train, fan_out=8) == 40


def test_synaptic_operations_reject_negative_fanout(spike_train):
    with pytest.raises(MetricError):
        synaptic_operations(spike_train, fan_out=-1)


def test_temporal_activity_matches_per_step_counts(spike_train):
    assert temporal_activity(spike_train) == [1.0, 2.0, 2.0]


def test_activity_bundle_is_consistent(spike_train):
    metrics = compute_activity_metrics(spike_train, fan_out=4, timestep=1e-3)
    assert metrics.total_spikes == 5
    assert metrics.neurons == 4
    assert metrics.timesteps == 3
    assert metrics.batch_size == 2
    assert metrics.neuron_updates == 24
    assert metrics.synaptic_operations == 20
    assert metrics.spike_density == pytest.approx(metrics.total_spikes / 24)
    assert sum(metrics.per_timestep) == metrics.total_spikes
    data = metrics.as_dict()
    assert data["total_spikes"] == 5


def test_two_dimensional_input_is_promoted(spike_train):
    summed = spike_train.sum(axis=0)
    assert total_spikes(summed) == 5
    assert spike_density(summed) == pytest.approx(5 / 8)


def test_invalid_rank_raises():
    with pytest.raises(MetricError):
        total_spikes(np.zeros(5))


def test_empty_tensor_raises():
    with pytest.raises(MetricError):
        total_spikes(np.zeros((0, 0, 0)))
