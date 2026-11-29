"""Unit tests for the energy estimation model."""

from __future__ import annotations

import pytest

from neurobench._core.energy.estimator import (
    DISCLAIMER,
    estimate_ann_energy,
    estimate_energy,
    estimate_snn_energy,
    resolve_profile,
)
from neurobench._core.energy.profiles import (
    ANN_FLOAT32,
    ANN_INT8,
    LIF_CPU_REFERENCE,
    EnergyProfile,
)
from neurobench._core.exceptions import ConfigurationError, EnergyEstimationError

# 1 pJ == 1e-12 J == 1e-9 mJ
PJ_TO_MJ = 1e-9


def test_ann_estimate_with_zero_memory_cost():
    profile = EnergyProfile(name="test", description="test", dram_access_pj=0.0)
    estimate = estimate_ann_energy(
        "ann", mac_operations=1_000_000, parameter_bytes=0, profile=profile
    )
    expected_compute = 1_000_000 * profile.mac_pj * profile.scale * PJ_TO_MJ
    assert estimate.compute_mj == pytest.approx(expected_compute)
    assert estimate.memory_mj == 0.0
    assert estimate.total_mj == pytest.approx(expected_compute)


def test_snn_estimate_is_sum_of_synaptic_and_neuron_terms():
    profile = EnergyProfile(
        name="test", description="test", synaptic_event_pj=1.0, neuron_update_pj=10.0
    )
    estimate = estimate_snn_energy(
        "snn",
        synaptic_operations=1_000,
        neuron_updates=100,
        parameter_bytes=0,
        profile=profile,
    )
    expected = (1_000 * 1.0 + 100 * 10.0) * PJ_TO_MJ
    assert estimate.compute_mj == pytest.approx(expected)
    assert estimate.operations == {"synaptic_events": 1000.0, "neuron_updates": 100.0}


def test_lower_precision_reduces_compute_energy():
    float32 = estimate_ann_energy(
        "a", mac_operations=10_000, parameter_bytes=0, profile=ANN_FLOAT32
    )
    int8 = estimate_ann_energy("a", mac_operations=10_000, parameter_bytes=0, profile=ANN_INT8)
    assert int8.compute_mj < float32.compute_mj


def test_precision_override_scales_costs():
    base = estimate_snn_energy(
        "s", synaptic_operations=1000, neuron_updates=0, profile=LIF_CPU_REFERENCE
    )
    low = estimate_snn_energy(
        "s",
        synaptic_operations=1000,
        neuron_updates=0,
        profile=LIF_CPU_REFERENCE,
        precision="int8",
    )
    assert low.compute_mj < base.compute_mj
    assert low.precision == "int8"


def test_memory_energy_grows_with_parameter_bytes():
    small = estimate_ann_energy("a", mac_operations=100, parameter_bytes=1000, profile=ANN_FLOAT32)
    large = estimate_ann_energy("a", mac_operations=100, parameter_bytes=1_000_000, profile=ANN_FLOAT32)
    assert large.memory_mj > small.memory_mj


def test_negative_operations_raise():
    with pytest.raises(EnergyEstimationError):
        estimate_ann_energy("a", mac_operations=-1, parameter_bytes=0)
    with pytest.raises(EnergyEstimationError):
        estimate_snn_energy("s", synaptic_operations=-1, neuron_updates=0)


def test_estimate_energy_dispatch():
    ann = estimate_energy("m", kind="ANN", mac_operations=10, profile=ANN_FLOAT32)
    assert ann.kind == "ann"
    snn = estimate_energy(
        "m", kind="snn", synaptic_operations=10, neuron_updates=1, profile=LIF_CPU_REFERENCE
    )
    assert snn.kind == "snn"
    with pytest.raises(EnergyEstimationError):
        estimate_energy("m", kind="quantum")


def test_estimates_carry_disclaimer():
    estimate = estimate_ann_energy("a", mac_operations=5, parameter_bytes=0)
    assert estimate.disclaimer == DISCLAIMER
    assert "model-based estimates" in estimate.disclaimer
    assert "not measurements of physical processor energy" in estimate.disclaimer


def test_resolve_profile_from_name_and_mapping():
    assert resolve_profile("lif_cpu_reference").name == "lif_cpu_reference"
    from_mapping = resolve_profile({"name": "custom", "description": "d", "mac_pj": 1.0})
    assert from_mapping.name == "custom"


def test_resolve_profile_rejects_unknown_name():
    with pytest.raises(EnergyEstimationError):
        resolve_profile("does-not-exist")


def test_profile_rejects_negative_costs():
    with pytest.raises(ConfigurationError):
        EnergyProfile(name="bad", description="bad", mac_pj=-1.0).validate()


def test_profile_rejects_unsupported_precision():
    with pytest.raises(ConfigurationError):
        EnergyProfile(name="bad", description="bad", precision="float8").validate()
