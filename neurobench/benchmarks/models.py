"""Reference ANN and SNN models used by the built-in benchmark suites.

The models deliberately avoid external neuromorphic libraries so the benchmark
suites run on a CPU-only machine with torch installed. They are small enough to
train in seconds yet exercise every metric in the framework:

* ``ReferenceANN`` — three-layer MLP with ReLU activations.
* ``ReferenceSNN`` — two spiking layers with a non-differentiable threshold and
  explicit spike recording, exposed through ``step()`` for per-timestep drive.
* ``RateEncodedSNN`` — a single-call variant that returns a spike raster so the
  monolithic SNN adapter path is exercised too.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn


def surrogate_spike(membrane: torch.Tensor, threshold: float = 1.0, slope: float = 25.0) -> torch.Tensor:
    """Heaviside spike with a fast-sigmoid surrogate gradient for training."""
    spike = (membrane >= threshold).to(membrane.dtype)
    surrogate = slope * torch.sigmoid(slope * (membrane - threshold))
    return spike.detach() - surrogate.detach() + surrogate


class LIFLayer(nn.Module):
    """Leaky integrate-and-fire layer holding explicit membrane state.

    Membrane potential follows ``v[t] = beta * v[t-1] * (1 - s[t-1]) + I[t]``
    with a hard reset after emission. The state is stored as a plain attribute
    rather than a buffer so it never enters state-dict saves.
    """

    def __init__(self, features: int, beta: float = 0.9, threshold: float = 1.0) -> None:
        super().__init__()
        self.features = features
        self.beta = beta
        self.threshold = threshold
        self.membrane: torch.Tensor | None = None

    def reset_state(self) -> None:
        self.membrane = None

    def forward(self, current: torch.Tensor) -> torch.Tensor:
        if self.membrane is None or self.membrane.shape != current.shape:
            self.membrane = torch.zeros_like(current)
        decayed = self.beta * self.membrane + current
        spikes = surrogate_spike(decayed, self.threshold)
        self.membrane = decayed * (1.0 - spikes.detach())
        return spikes


class ReferenceANN(nn.Module):
    """Dense MLP baseline for classification benchmarks."""

    def __init__(self, input_size: int = 64, hidden_size: int = 128, classes: int = 10) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs.flatten(start_dim=1))


class ReferenceSNN(nn.Module):
    """Two-layer spiking MLP driven timestep-by-timestep via :meth:`step`."""

    def __init__(
        self,
        input_size: int = 64,
        hidden_size: int = 128,
        classes: int = 10,
        timesteps: int = 25,
        beta: float = 0.9,
    ) -> None:
        super().__init__()
        self.timesteps = timesteps
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.classes = classes
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.lif1 = LIFLayer(hidden_size, beta=beta)
        self.fc2 = nn.Linear(hidden_size, classes)
        self.lif2 = LIFLayer(classes, beta=beta)
        self.spike_record: torch.Tensor | None = None

    # ------------------------------------------------------------- lifecycle
    def reset_state(self) -> None:
        self.lif1.reset_state()
        self.lif2.reset_state()
        self.spike_record = None

    def reset(self) -> None:  # alias used by the adapter
        self.reset_state()

    # ---------------------------------------------------------------- stepping
    def step(self, inputs: torch.Tensor) -> torch.Tensor:
        """Process one timestep and append the output spike frame to the record."""
        flat = inputs.flatten(start_dim=1)
        hidden = self.lif1(self.fc1(flat))
        output = self.lif2(self.fc2(hidden))
        frame = output.detach().unsqueeze(0)
        self.spike_record = frame if self.spike_record is None else torch.cat([self.spike_record, frame], dim=0)
        return output

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Run ``timesteps`` and return the readout membrane potential.

        The output is the *membrane potential* of the spiking output layer, not
        its spike count. A spike count is a non-differentiable, integer-valued
        quantity: back-propagating through it gives a gradient that never moves
        the loss below what quantisation allows, so accuracy stalls at chance
        even though the loss curve looks like it is learning.

        The membrane potential carries the surrogate gradient from
        :func:`surrogate_spike` and is the standard rate-code readout for
        training spiking networks. Spike *activity* is unaffected: it is still
        recorded by :meth:`step` in ``spike_record``, so every activity metric
        keeps describing real spikes rather than this readout.
        """
        flat = inputs.flatten(start_dim=1)
        self.reset_state()
        for _ in range(self.timesteps):
            self.step(flat)
        return self.lif2.membrane


class InputEncodedSNN(nn.Module):
    """Monolithic SNN that spikes over fixed random projections.

    Each timestep adds a reproducible Gaussian current per class; the class
    with the strongest input projection therefore reaches threshold faster.
    The module returns the whole ``(timesteps, batch, classes)`` spike train,
    which is the shape the framework expects from an output-spiking model.
    """

    def __init__(
        self,
        input_size: int = 64,
        classes: int = 10,
        timesteps: int = 16,
        beta: float = 0.9,
        threshold: float = 1.0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.classes = classes
        self.timesteps = timesteps
        self.T = timesteps
        self.beta = beta
        self.threshold = threshold
        generator = torch.Generator().manual_seed(seed)
        weights = torch.randn(input_size, classes, generator=generator) / math.sqrt(input_size)
        self.projection = nn.Parameter(weights, requires_grad=False)

    def reset_state(self) -> None:
        """Stateless across calls; the plateau is simulated inside forward."""

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        flat = inputs.flatten(start_dim=1)
        current = torch.relu(flat @ self.projection)
        membrane = torch.zeros_like(current)
        frames: list[torch.Tensor] = []
        for _ in range(self.timesteps):
            membrane = self.beta * membrane + current
            spikes = (membrane >= self.threshold).to(current.dtype)
            membrane = membrane * (1.0 - spikes)
            frames.append(spikes)
        return torch.stack(frames, dim=0)


class RateEncodedSNN(nn.Module):
    """Single-call SNN returning a ``(timesteps, batch, classes)`` spike raster.

    The input is presented unchanged at every timestep (rate encoding of a
    static sample). Output currents leaky-integrate inside the single forward
    call, so the module demonstrates the monolithic adapter path where a model
    owns its own simulation loop.
    """

    def __init__(
        self,
        input_size: int = 64,
        classes: int = 10,
        timesteps: int = 16,
        beta: float = 0.85,
        threshold: float = 0.8,
    ) -> None:
        super().__init__()
        self.T = timesteps
        self.timesteps = timesteps
        self.input_size = input_size
        self.classes = classes
        self.beta = beta
        self.threshold = threshold
        self.fc = nn.Linear(input_size, classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        flat = inputs.flatten(start_dim=1)
        current = self.fc(flat)
        membrane = torch.zeros_like(current)
        frames = []
        for _ in range(self.T):
            membrane = self.beta * membrane + current
            spikes = (membrane >= self.threshold).to(current.dtype)
            membrane = membrane * (1.0 - spikes)
            frames.append(spikes.detach())
        return torch.stack(frames, dim=0)


def train_classifier(
    model: nn.Module,
    data: Iterable[tuple[torch.Tensor, torch.Tensor]],
    *,
    epochs: int = 3,
    learning_rate: float = 1e-2,
    snn: bool = False,
) -> list[float]:
    """Train ``model`` with cross-entropy and return per-epoch losses.

    Spiking models are trained through their rate-coded outputs (spike counts)
    with the surrogate gradient supplied by :func:`surrogate_spike`. Inputs are
    cast to the model's parameter dtype so reduced-precision models train too.
    """
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    losses: list[float] = []
    parameter_dtype = next(model.parameters()).dtype
    for _ in range(epochs):
        epoch_loss = 0.0
        batches = 0
        for inputs, targets in data:
            if snn and hasattr(model, "reset_state"):
                model.reset_state()
            optimiser.zero_grad()
            logits = model(inputs.to(parameter_dtype))
            loss = criterion(logits.float(), targets)
            loss.backward()
            optimiser.step()
            epoch_loss += float(loss.item())
            batches += 1
        losses.append(epoch_loss / max(1, batches))
    return losses


def synthetic_classification_data(
    *,
    samples: int = 512,
    input_size: int = 64,
    classes: int = 10,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Linearly separable toy data, enough to sanity-check the full pipeline."""
    generator = torch.Generator().manual_seed(seed)
    centroids = torch.randn(classes, input_size, generator=generator) * 2.0
    targets = torch.randint(0, classes, (samples,), generator=generator)
    noise = torch.randn(samples, input_size, generator=generator) * 0.4
    inputs = centroids[targets] + noise
    return inputs, targets


def make_batches(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    *,
    batch_size: int = 64,
    shuffle: bool = False,
    seed: int = 0,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Split tensors into ``(inputs, targets)`` batches."""
    indices = torch.arange(inputs.shape[0])
    if shuffle:
        generator = torch.Generator().manual_seed(seed)
        indices = torch.randperm(indices.numel(), generator=generator)
    return [
        (inputs[index].clone(), targets[index].clone())
        for index in indices.split(batch_size)
    ]


def count_parameters(model: nn.Module) -> int:
    """Total parameter count, for reporting in example output."""
    return sum(parameter.numel() for parameter in model.parameters())


__all__ = [
    "InputEncodedSNN",
    "LIFLayer",
    "RateEncodedSNN",
    "ReferenceANN",
    "ReferenceSNN",
    "count_parameters",
    "make_batches",
    "surrogate_spike",
    "synthetic_classification_data",
    "train_classifier",
]
