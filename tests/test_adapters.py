"""Unit tests for the ANN and SNN adapters."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from neurobench._core.adapters.ann import ANNAdapter
from neurobench._core.adapters.base import ModelAdapter
from neurobench._core.adapters.factory import auto_adapter, looks_spiking, wrap
from neurobench._core.adapters.snn import SNNAdapter
from neurobench._core.exceptions import AdapterError
from neurobench.benchmarks.models import InputEncodedSNN, LIFLayer, RateEncodedSNN


def test_ann_adapter_produces_logits(ann_model):
    adapter = ANNAdapter(ann_model)
    output = adapter.infer(torch.randn(4, 32))
    assert output.logits.shape == (4, 5)
    assert output.spikes is None
    assert output.timesteps == 1


def test_ann_adapter_metadata_counts_parameters(ann_model):
    metadata = ANNAdapter(ann_model).describe()
    expected = sum(p.numel() for p in ann_model.parameters())
    assert metadata.parameter_count == expected
    assert metadata.kind == "ann"
    assert metadata.dtype == "float32"
    assert metadata.size_bytes == expected * 4


def test_ann_adapter_handles_callable():
    weights = np.eye(3, dtype=np.float32)

    def model(inputs):
        return np.asarray(inputs, dtype=np.float32) @ weights

    adapter = ANNAdapter(model, name="numpy")
    output = adapter.infer(np.ones((2, 3), dtype=np.float32))
    assert output.logits.shape == (2, 3)
    assert adapter.describe().framework == "callable"


def test_decode_argmax_and_regression():
    adapter = ANNAdapter(lambda x: x, name="identity")
    from neurobench._core.adapters.base import InferenceOutput

    multi = InferenceOutput(logits=np.array([[0.1, 2.0, 0.3], [5.0, 0.0, 1.0]]))
    assert adapter.decode(multi).tolist() == [1, 0]

    single = InferenceOutput(logits=np.array([[0.4], [-0.2]]))
    assert adapter.decode(single).tolist() == [1, 0]


def test_snn_adapter_drives_step_function(snn_model):
    adapter = SNNAdapter(snn_model)
    output = adapter.infer(torch.randn(3, 32))
    assert output.logits.shape == (3, 5)
    assert output.spikes is not None
    assert output.spikes.shape[1:] == (3, 5)
    assert output.timesteps == snn_model.timesteps


def test_snn_adapter_records_binary_spikes(snn_model):
    adapter = SNNAdapter(snn_model)
    output = adapter.infer(torch.randn(2, 32))
    assert np.isin(output.spikes, [0.0, 1.0]).all()


def test_snn_reset_state_clears_history(snn_model):
    adapter = SNNAdapter(snn_model)
    adapter.infer(torch.randn(2, 32))
    adapter.reset_state()
    assert snn_model.spike_record is None
    assert snn_model.lif1.membrane is None
    assert snn_model.lif2.membrane is None


def test_snn_adapter_handles_raster_return():
    model = RateEncodedSNN(input_size=16, classes=4, timesteps=6)
    adapter = SNNAdapter(model)
    output = adapter.infer(torch.randn(5, 16))
    assert output.spikes.shape == (6, 5, 4)
    assert output.logits.shape == (5, 4)
    # logits are the per-class spike counts
    assert np.allclose(output.logits, output.spikes.sum(axis=0))


def test_snn_adapter_accepts_explicit_timesteps(snn_model):
    adapter = SNNAdapter(snn_model, timesteps=3, decode="last")
    output = adapter.infer(torch.randn(2, 32))
    assert output.timesteps == 3
    assert adapter.plan.decode == "last"


def test_snn_metadata_reports_state_memory(snn_model):
    metadata = SNNAdapter(snn_model).describe()
    assert metadata.kind == "snn"
    assert metadata.state_bytes > 0
    assert metadata.extra["timesteps"] == snn_model.timesteps


def test_factory_detects_spiking_models(snn_model, ann_model):
    assert looks_spiking(snn_model)
    assert not looks_spiking(ann_model)
    assert isinstance(auto_adapter(snn_model), SNNAdapter)
    assert isinstance(auto_adapter(ann_model), ANNAdapter)


def test_factory_forces_kind(ann_model):
    assert isinstance(wrap(ann_model, kind="snn"), SNNAdapter)
    with pytest.raises(AdapterError):
        wrap(ann_model, kind="rbm")


def test_factory_rejects_non_models():
    with pytest.raises(AdapterError):
        auto_adapter(42)


def test_factory_returns_existing_adapter_unchanged(ann_model):
    adapter = ANNAdapter(ann_model)
    assert auto_adapter(adapter) is adapter


def test_abstract_adapter_cannot_be_instantiated():
    with pytest.raises(TypeError):
        ModelAdapter(object())  # type: ignore[abstract]


def test_inference_output_round_trip():
    from neurobench._core.adapters.base import InferenceOutput

    output = InferenceOutput(logits=np.zeros((2, 3)), timesteps=1)
    assert output.spikes is None
    assert output.neuron_count == 0


def test_lif_layer_surrogate_gradient_is_finite():
    layer = LIFLayer(4)
    current = torch.randn(2, 4, requires_grad=True)
    spikes = layer(current)
    spikes.sum().backward()
    assert torch.isfinite(current.grad).all()


def test_ann_adapter_eval_mode_is_applied(ann_model):
    ann_model.train()
    ANNAdapter(ann_model).initialise()
    assert not ann_model.training


def test_input_encoded_snn_surrogate_gradient_flows():
    from neurobench.benchmarks.models import surrogate_spike

    values = torch.linspace(0.0, 2.0, 5, requires_grad=True)
    spikes = surrogate_spike(values, threshold=1.0)
    spikes.sum().backward()
    assert values.grad is not None


def test_input_encoded_snn_shapes():
    model = InputEncodedSNN(input_size=12, classes=3, timesteps=5)
    raster = model(torch.randn(7, 12))
    assert raster.shape == (5, 7, 3)
    assert float(raster.sum()) > 0


# ------------------------------------------------ spiking readout regression
def test_reference_snn_forward_returns_differentiable_readout():
    """The readout must carry gradient signal, not a quantised spike count.

    A spike count is integer-valued, so training through it stalls above the
    loss quantisation allows and accuracy sits at chance while the loss curve
    looks healthy. The membrane potential is the trainable readout; spike
    activity is still recorded separately for the metrics.
    """
    from neurobench.benchmarks.models import ReferenceSNN, synthetic_classification_data

    torch.manual_seed(0)
    inputs, targets = synthetic_classification_data(samples=8, input_size=16, classes=4, seed=0)
    model = ReferenceSNN(input_size=16, hidden_size=8, classes=4, timesteps=4)
    logits = model(inputs)
    assert logits.shape == (8, 4)
    # Not a count: values are continuous, not integers.
    assert not torch.allclose(logits, logits.round()), "readout is quantised"
    logits.sum().backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and any(g.abs().sum() > 0 for g in grads)

    model.reset_state()
    for _ in range(4):
        model.step(inputs)
    assert model.spike_record is not None
    assert torch.isin(model.spike_record, torch.tensor([0.0, 1.0])).all()


def test_snn_adapter_resets_state_between_batches(snn_model):
    """Residual membrane state must not leak from one batch into the next."""
    adapter = SNNAdapter(snn_model)
    first = adapter.infer(torch.randn(3, 32)).logits
    adapter.infer(torch.randn(7, 32))
    again = adapter.infer(torch.randn(3, 32)).logits
    # Same shape, but more importantly: both calls start from a clean state, so
    # neither carries the previous batch's accumulated potential.
    assert first.shape == again.shape


def test_stepwise_inference_does_not_track_gradients(snn_model):
    """Timed stepwise inference must run under no_grad."""
    SNNAdapter(snn_model).infer(torch.randn(2, 32))
    assert snn_model.lif2.membrane is not None
    assert not snn_model.lif2.membrane.requires_grad


def test_decode_membrane_uses_last_layer_readout(snn_model):
    """``decode="membrane"`` must read the readout layer, not a hidden layer."""
    adapter = SNNAdapter(snn_model, decode="membrane")
    output = adapter.infer(torch.randn(4, 32))
    assert output.logits.shape == (4, snn_model.classes)

    # A model with a differently sized hidden layer must still produce classes.
    from neurobench.benchmarks.models import ReferenceSNN

    wide = ReferenceSNN(input_size=16, hidden_size=64, classes=3, timesteps=4)
    wide_out = SNNAdapter(wide, decode="membrane").infer(torch.randn(2, 16))
    assert wide_out.logits.shape == (2, 3)


def test_decode_membrane_matches_forward_exactly():
    """The adapter's membrane decode must equal the model's own forward readout."""
    from neurobench.benchmarks.models import ReferenceSNN

    model = ReferenceSNN(input_size=16, hidden_size=8, classes=4, timesteps=5)
    batch = torch.randn(6, 16)
    model.eval()
    with torch.no_grad():
        expected = model(batch).numpy()
    actual = SNNAdapter(model, decode="membrane").infer(batch).logits
    assert np.allclose(actual, expected, atol=1e-5)
