"""SeizureNet1D, the floating-point network of variants v0, v1 and v2 (SPEC.md, Task 4.2, N9).

Each of the three blocks is ``Conv1d(bias=True, padding=dil*(k-1)//2)`` → ``BatchNorm1d``
→ ``ReLU`` → ``MaxPool1d(pool)`` when ``pool > 1``. A global average over time and
``Linear(32, 2)`` follow. :meth:`SeizureNet1D.forward` returns the logits ``[B, 2]`` and
:meth:`SeizureNet1D.score` returns ``z1 - z0``, the head of N6.

The layer stacks are N9's, :data:`seizure.config.VARIANT_LAYERS`. :func:`arch_stats`
computes N9's columns (parameters, weight bytes, MACs, receptive field) from them.
Parameters are counted over the convolution and linear weights and biases: N9's count,
which is also the count after BatchNorm folding (N8). BatchNorm adds a scale and a shift
per channel on top (open question O5, decision D44).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn

from seizure.config import ALLOWED_N_CHANNELS, VARIANT_LAYERS, LayerCfg, conv_out_len

__all__ = [
    "N_CLASSES",
    "ArchStats",
    "ConvBlock",
    "SeizureNet1D",
    "arch_stats",
    "batchnorm_parameters",
    "conv_linear_parameters",
    "variant_layers",
]

#: Two logits: z0 (interictal) and z1 (preictal).
N_CLASSES = 2


def variant_layers(variant: str) -> tuple[LayerCfg, ...]:
    """N9's layers of ``variant`` as config layer objects."""
    try:
        stack = VARIANT_LAYERS[variant]
    except KeyError:
        raise ValueError(f"unknown variant {variant!r}; known: {sorted(VARIANT_LAYERS)}") from None
    keys = ("out", "k", "stride", "dilation", "pool")
    return tuple(LayerCfg(**dict(zip(keys, layer, strict=True))) for layer in stack)


class ConvBlock(nn.Module):
    """Conv1d → BatchNorm1d → ReLU → MaxPool1d (the pool only when ``pool > 1``)."""

    def __init__(self, in_channels: int, layer: LayerCfg) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            layer.out,
            layer.k,
            stride=layer.stride,
            padding=layer.pad,
            dilation=layer.dilation,
            bias=True,
        )
        self.bn = nn.BatchNorm1d(layer.out)
        self.relu = nn.ReLU()
        self.pool: nn.Module = nn.MaxPool1d(layer.pool) if layer.pool > 1 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.relu(self.bn(self.conv(x))))


class SeizureNet1D(nn.Module):
    """The FP32 network of one N9 variant for ``n_ch`` input channels."""

    def __init__(self, variant: str, n_ch: int) -> None:
        super().__init__()
        if n_ch not in ALLOWED_N_CHANNELS:
            raise ValueError(f"n_ch must be one of {ALLOWED_N_CHANNELS}, got {n_ch}")
        layers = variant_layers(variant)
        if len(layers) != 3:
            raise ValueError(f"variant {variant} has {len(layers)} layers; the network has 3")
        self.variant = variant
        self.n_ch = n_ch
        self.conv1 = ConvBlock(n_ch, layers[0])
        self.conv2 = ConvBlock(layers[0].out, layers[1])
        self.conv3 = ConvBlock(layers[1].out, layers[2])
        self.fc = nn.Linear(layers[2].out, N_CLASSES)

    @property
    def blocks(self) -> tuple[ConvBlock, ConvBlock, ConvBlock]:
        return (self.conv1, self.conv2, self.conv3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits ``[B, 2]`` for windows ``[B, n_ch, samples]``."""
        for block in self.blocks:
            x = block(x)
        return self.fc(x.mean(dim=2))

    def score(self, x: torch.Tensor) -> torch.Tensor:
        """``z1 - z0`` per window (N6)."""
        z = self(x)
        return z[:, 1] - z[:, 0]

    def trace_shapes(self, x: torch.Tensor) -> list[tuple[str, tuple[int, ...]]]:
        """Shape of every intermediate tensor of one forward pass, batch dimension dropped:
        the input, each convolution (after BatchNorm and ReLU), each pool, the global
        average and the logits."""
        shapes = [("input", tuple(x.shape[1:]))]
        for i, block in enumerate(self.blocks, start=1):
            x = block.relu(block.bn(block.conv(x)))
            shapes.append((f"conv{i}", tuple(x.shape[1:])))
            if not isinstance(block.pool, nn.Identity):
                x = block.pool(x)
                shapes.append((f"pool{i}", tuple(x.shape[1:])))
        g = x.mean(dim=2)
        shapes.append(("gap", tuple(g.shape[1:])))
        shapes.append(("fc", tuple(self.fc(g).shape[1:])))
        return shapes


def conv_linear_parameters(model: nn.Module) -> int:
    """Weights and biases of every Conv1d and Linear layer: N9's parameter count (D44)."""
    return sum(
        p.numel()
        for m in model.modules()
        if isinstance(m, (nn.Conv1d, nn.Linear))
        for p in m.parameters(recurse=False)
    )


def batchnorm_parameters(model: nn.Module) -> int:
    """BatchNorm scales and shifts: two per channel, folded away before QAT (N8)."""
    return sum(
        p.numel()
        for m in model.modules()
        if isinstance(m, nn.BatchNorm1d)
        for p in m.parameters(recurse=False)
    )


@dataclass(frozen=True)
class ArchStats:
    """N9's columns for one variant and channel count."""

    variant: str
    n_channels: int
    parameters: int  # convolution and linear weights and biases
    weight_bytes: int  # int8 weights, biases excluded
    macs: int  # multiply-accumulates per window, the FC layer included
    receptive_field: int  # samples of input that one conv3 output sees
    lengths: tuple[int, ...]  # time length after each layer, pooling included

    def as_dict(self) -> dict[str, object]:
        return {
            "variant": self.variant,
            "n_channels": self.n_channels,
            "parameters": self.parameters,
            "weight_bytes": self.weight_bytes,
            "macs": self.macs,
            "receptive_field": self.receptive_field,
            "lengths": list(self.lengths),
        }


def arch_stats(variant: str, n_ch: int, window_samples: int) -> ArchStats:
    """Parameters, weight bytes, MACs and receptive field from N9's formulas."""
    return _stats(variant, n_ch, window_samples, variant_layers(variant))


def _stats(variant: str, n_ch: int, window: int, layers: Sequence[LayerCfg]) -> ArchStats:
    params = weight_bytes = macs = 0
    receptive, jump = 1, 1
    length, in_ch = window, n_ch
    lengths = []
    for layer in layers:
        out_len = conv_out_len(length, layer)
        weights = layer.out * in_ch * layer.k
        params += weights + layer.out
        weight_bytes += weights
        macs += out_len * weights
        receptive += (layer.k - 1) * layer.dilation * jump
        jump *= layer.stride
        if layer.pool > 1:
            receptive += (layer.pool - 1) * jump
            jump *= layer.pool
        length = out_len // layer.pool
        lengths.append(length)
        in_ch = layer.out
    head = N_CLASSES * in_ch
    return ArchStats(
        variant=variant,
        n_channels=n_ch,
        parameters=params + head + N_CLASSES,
        weight_bytes=weight_bytes + head,
        macs=macs + head,
        receptive_field=receptive,
        lengths=tuple(lengths),
    )
