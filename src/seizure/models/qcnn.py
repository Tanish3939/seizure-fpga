"""Brevitas QAT version of the folded network (SPEC.md, Task 5.2).

:class:`QuantSeizureNet` mirrors :class:`~seizure.models.fold_bn.FoldedSeizureNet`:

- **Input.** An ``IntQuantTensor`` with scale 1, zero-point 0, 8-bit signed: the data
  are already the integer ``x8`` values of N4.
- **Convolutions.** ``QuantConv1d`` with ``Int8WeightPerTensorFixedPoint`` weights
  (per-tensor power-of-two scale from the largest weight, narrow range, so [-127, 127])
  and ``Int32Bias`` biases (scale = weight scale × input scale).
- **Activations.** ``QuantReLU`` with :class:`Uint8ActPoT`: ``Uint8ActPerTensorFixedPoint``
  (a learned per-tensor power-of-two scale) that rounds half up like N1's
  ``rshift_round``, so QAT sees the requantisation of N5 exactly. Then max-pooling:
  Brevitas 0.13 has no ``QuantMaxPool1d``; ``F.max_pool1d`` on an ``IntQuantTensor``
  keeps its scale and integer grid, which is what that layer did.
- **Head.** :class:`HalfUpMean`, the rounded global average of N6 that keeps the conv3
  scale, then ``QuantLinear`` with ``Int8WeightPerTensorFixedPoint`` and ``Int32Bias``.

With power-of-two scales every value is an integer times its scale, and every integer
the network forms stays below 2^24, so float32 holds the products and sums exactly: the
model computes N5-N6 on the integers (the golden model, :mod:`seizure.golden.cnn_int`,
remains the arbiter). That needs convolutions that only multiply and add, so the model
runs them inside :func:`exact_convs` (D52). ``weight_bits=4, act_bits=4`` gives the INT4
run of Task 5.6.

Activation scales start from statistics: :func:`calibrate` runs training data through
the model and sets each scale to the mean of the per-batch 99.999th percentiles, rounded
up to a power of two; QAT then learns them (decision D53).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from contextlib import AbstractContextManager
from typing import Any

import brevitas.jit
import torch
from brevitas.core.scaling.standalone import ParameterFromRuntimeStatsScaling
from brevitas.nn import QuantConv1d, QuantLinear, QuantReLU
from brevitas.quant import Int8WeightPerTensorFixedPoint, Int32Bias, Uint8ActPerTensorFixedPoint
from brevitas.quant_tensor import IntQuantTensor
from torch import nn
from torch.nn import functional as F

from seizure.models.fold_bn import FoldedSeizureNet

__all__ = [
    "HalfUpMean",
    "QuantSeizureNet",
    "RoundHalfUpSte",
    "Uint8ActPoT",
    "calibrate",
    "calibrate_max_abs",
    "exact_convs",
    "layer_scales",
    "set_activation_stat",
]


def exact_convs() -> AbstractContextManager[None]:
    """A context in which PyTorch's CPU convolutions add integers exactly (D52).

    NNPACK computes a stride-1, undilated convolution of a batch of 16 or more through
    FFT or Winograd transforms. Their float32 rounding leaves the accumulator a few ulps
    off its integer, and a value on a rounding tie then rounds the wrong way. Without
    NNPACK, PyTorch forms the products and adds them (im2col and a matrix product), which
    is exact for integers below 2^24. The context turns NNPACK off and restores the flag.
    """
    return torch.backends.nnpack.flags(enabled=False)


#: Activation statistics are collected only by :func:`calibrate`, which then fixes the
#: scales itself; training never reaches this many steps.
_NEVER = 2**31 - 1


class RoundHalfUpSte(brevitas.jit.ScriptModule):
    """``floor(x + 0.5)`` with a straight-through gradient: N1's rounding."""

    def __init__(self) -> None:  # an explicit signature, for Brevitas's injector
        super().__init__()

    @brevitas.jit.script_method
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + (torch.floor(x + 0.5) - x).detach()


class Uint8ActPoT(Uint8ActPerTensorFixedPoint):
    """Unsigned 8-bit activations with a power-of-two scale, rounded half up."""

    float_to_int_impl = RoundHalfUpSte
    scaling_stats_momentum = None  # calibration averages the per-batch statistics
    collect_stats_steps = _NEVER


class HalfUpMean(nn.Module):
    """Global average over time of N6: ``rshift_round(sum_t a, log2 T)`` on the integers.

    The result keeps the input's scale; the gradient is that of the plain mean.
    """

    def forward(self, x: IntQuantTensor) -> IntQuantTensor:
        q = x.value / x.scale
        mean = q.mean(dim=2)
        g = mean + (torch.floor(mean + 0.5) - mean).detach()
        scale = x.scale.reshape(())
        return IntQuantTensor(
            g * scale, scale, x.zero_point.reshape(()), x.bit_width, x.signed, x.training
        )


def _quantizers(weight_bits: int, act_bits: int) -> tuple[Any, Any]:
    weight = Int8WeightPerTensorFixedPoint
    act = Uint8ActPoT
    if weight_bits != 8:
        weight = weight.let(bit_width=weight_bits)
    if act_bits != 8:
        act = act.let(bit_width=act_bits)
    return weight, act


class QuantSeizureNet(nn.Module):
    """The QAT network, initialised from a folded FP32 network."""

    def __init__(self, folded: FoldedSeizureNet, weight_bits: int = 8, act_bits: int = 8) -> None:
        super().__init__()
        self.variant = folded.variant
        self.n_ch = folded.n_ch
        self.pools = folded.pools
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        weight_quant, act_quant = _quantizers(weight_bits, act_bits)
        convs = []
        for conv in folded.convs:
            q = QuantConv1d(
                conv.in_channels,
                conv.out_channels,
                conv.kernel_size[0],
                stride=conv.stride[0],
                padding=conv.padding[0],
                dilation=conv.dilation[0],
                bias=True,
                weight_quant=weight_quant,
                bias_quant=Int32Bias,
                return_quant_tensor=True,
            )
            with torch.no_grad():
                q.weight.copy_(conv.weight)
                q.bias.copy_(conv.bias)
            convs.append(q)
        self.convs = nn.ModuleList(convs)
        self.relus = nn.ModuleList(
            QuantReLU(act_quant=act_quant, return_quant_tensor=True) for _ in convs
        )
        self.gap = HalfUpMean()
        self.fc = QuantLinear(
            folded.fc.in_features,
            folded.fc.out_features,
            bias=True,
            weight_quant=weight_quant,
            bias_quant=Int32Bias,
            return_quant_tensor=False,
        )
        with torch.no_grad():
            self.fc.weight.copy_(folded.fc.weight)
            self.fc.bias.copy_(folded.fc.bias)

    def quant_input(self, x: torch.Tensor) -> IntQuantTensor:
        """The integer ``x8`` windows as an 8-bit signed tensor of scale 1."""
        one = torch.ones((), dtype=x.dtype, device=x.device)
        return IntQuantTensor(x, one, torch.zeros_like(one), one * 8, True, self.training)

    def trace(self, x: torch.Tensor) -> dict[str, Any]:
        """Every quantised tensor of one forward pass: ``conv1``-``conv3`` (after ReLU and
        pooling), ``g`` and the logits ``z`` (float)."""
        q = self.quant_input(x)
        out: dict[str, Any] = {"input": q}
        layers = zip(self.convs, self.relus, self.pools, strict=True)
        with exact_convs():
            for i, (conv, relu, pool) in enumerate(layers):
                q = relu(conv(q))
                if pool > 1:
                    q = F.max_pool1d(q, pool)
                out[f"conv{i + 1}"] = q
        out["g"] = self.gap(q)
        out["z"] = self.fc(out["g"])
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits ``[B, 2]`` for integer windows ``[B, n_ch, samples]``."""
        return self.trace(x)["z"]

    def score(self, x: torch.Tensor) -> torch.Tensor:
        """``z1 - z0`` per window, in real units (divide by the score scale for integers)."""
        z = self(x)
        return z[:, 1] - z[:, 0]


def _act_scalings(model: nn.Module) -> list[ParameterFromRuntimeStatsScaling]:
    return [m for m in model.modules() if isinstance(m, ParameterFromRuntimeStatsScaling)]


@torch.no_grad()
def calibrate(model: QuantSeizureNet, batches: Iterable[torch.Tensor]) -> int:
    """Set the activation scales from the statistics of ``batches`` (training data).

    Runs the batches in training mode without gradients, then fixes each scale to the
    mean of its per-batch 99.999th percentiles, rounded up to a power of two. Returns the
    number of batches seen. The model is left in training mode.
    """
    model.train()
    n = 0
    for x in batches:
        model(x)
        n += 1
    if n == 0:
        raise ValueError("calibration needs at least one batch")
    for scaling in _act_scalings(model):
        scaling.init_scale()
    return n


@torch.no_grad()
def set_activation_stat(model: QuantSeizureNet, layer: int, stat: float) -> None:
    """Fix the activation scale after convolution ``layer`` (0-based) from the statistic
    ``stat``, as :func:`calibrate` does with its averaged percentiles: the scale becomes
    ``2^ceil(log2(stat / 2^act_bits))``, the smallest power of two whose
    ``2^act_bits`` steps reach ``stat``."""
    if not (math.isfinite(stat) and stat > 0):
        raise ValueError(f"conv{layer + 1}: an activation statistic must be positive, got {stat}")
    (scaling,) = _act_scalings(model.relus[layer])
    scaling.counter = 0
    scaling.buffer.fill_(stat)
    scaling.value.fill_(1.0)
    scaling.init_scale()


@torch.no_grad()
def calibrate_max_abs(model: QuantSeizureNet, batches: Sequence[torch.Tensor]) -> list[float]:
    """Set the activation scales from the largest activations of ``batches`` (Phase 6's
    post-training quantisation, Task 6.1); returns those maxima, conv1 first. ``batches``
    is read once per layer.

    Layer by layer: with the earlier scales already fixed, the batches run through the
    quantised network up to the layer, and its scale is fixed (by
    :func:`set_activation_stat`) to cover the largest value after ReLU. Every scale is
    thus a power of two that no calibration window saturates by more than one step. The
    model is left in eval mode.
    """
    if len(batches) == 0:
        raise ValueError("calibration needs at least one batch")
    model.eval()
    maxima: list[float] = []
    for layer in range(len(model.convs)):
        largest = 0.0
        for x in batches:
            q = model.quant_input(x)
            with exact_convs():
                for i, (conv, relu, pool) in enumerate(
                    zip(model.convs, model.relus, model.pools, strict=True)
                ):
                    c = conv(q)
                    if i == layer:
                        largest = max(largest, float(torch.relu(c.value).max()))
                        break
                    q = relu(c)
                    if pool > 1:
                        q = F.max_pool1d(q, pool)
        if largest <= 0.0:
            raise ValueError(
                f"conv{layer + 1}: every activation is 0 on the calibration windows, so no "
                "scale can be chosen"
            )
        set_activation_stat(model, layer, largest)
        maxima.append(largest)
    return maxima


@torch.no_grad()
def layer_scales(model: QuantSeizureNet, window: int) -> dict[str, float]:
    """The scales of the trained model in eval mode, by name.

    ``in1``-``in3`` and ``w1``-``w3`` are each convolution's input and weight scales,
    ``out1``-``out3`` its activation scales, ``w_fc`` the FC weight scale and ``g`` the
    FC input scale (= ``out3``).
    """
    was_training = model.training
    model.eval()
    trace = model.trace(torch.zeros((1, model.n_ch, window)))
    scales: dict[str, float] = {}
    s_in = 1.0
    for i, conv in enumerate(model.convs, start=1):
        scales[f"in{i}"] = s_in
        scales[f"w{i}"] = float(conv.quant_weight().scale)
        s_in = float(trace[f"conv{i}"].scale)
        scales[f"out{i}"] = s_in
    scales["g"] = float(trace["g"].scale)
    scales["w_fc"] = float(model.fc.quant_weight().scale)
    model.train(was_training)
    return scales
