"""BatchNorm folding (SPEC.md, Task 5.1, N8).

:func:`fold` turns a trained :class:`~seizure.models.cnn.SeizureNet1D` into a
:class:`FoldedSeizureNet` with plain biased convolutions and no BatchNorm. Each output
channel's weights and bias absorb its BatchNorm in eval mode (N8)::

    w' = γ w / √(σ² + ε)        b' = β + γ (b - μ) / √(σ² + ε)

The arithmetic runs in float64 and the result is stored in float32. Folded and unfolded
networks give the same outputs in eval mode to within float32 rounding (tested to 1e-5).
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from seizure.config import ALLOWED_N_CHANNELS
from seizure.models.cnn import N_CLASSES, SeizureNet1D, variant_layers

__all__ = ["FoldedSeizureNet", "fold"]


class FoldedSeizureNet(nn.Module):
    """Three ``Conv1d(bias=True)`` → ReLU → MaxPool1d (when ``pool > 1``) blocks, a global
    average over time and ``Linear(32, 2)``: SeizureNet1D with BatchNorm folded away."""

    def __init__(self, variant: str, n_ch: int) -> None:
        super().__init__()
        if n_ch not in ALLOWED_N_CHANNELS:
            raise ValueError(f"n_ch must be one of {ALLOWED_N_CHANNELS}, got {n_ch}")
        layers = variant_layers(variant)
        self.variant = variant
        self.n_ch = n_ch
        self.pools = tuple(layer.pool for layer in layers)
        convs = []
        in_ch = n_ch
        for layer in layers:
            convs.append(
                nn.Conv1d(
                    in_ch,
                    layer.out,
                    layer.k,
                    stride=layer.stride,
                    padding=layer.pad,
                    dilation=layer.dilation,
                    bias=True,
                )
            )
            in_ch = layer.out
        self.convs = nn.ModuleList(convs)
        self.fc = nn.Linear(in_ch, N_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits ``[B, 2]`` for windows ``[B, n_ch, samples]``."""
        for conv, pool in zip(self.convs, self.pools, strict=True):
            x = F.relu(conv(x))
            if pool > 1:
                x = F.max_pool1d(x, pool)
        return self.fc(x.mean(dim=2))

    def score(self, x: torch.Tensor) -> torch.Tensor:
        """``z1 - z0`` per window (N6)."""
        z = self(x)
        return z[:, 1] - z[:, 0]


@torch.no_grad()
def fold(model: SeizureNet1D) -> FoldedSeizureNet:
    """Fold each block's BatchNorm (running statistics) into its convolution (N8).

    The result is in eval mode; ``model`` is not changed.
    """
    folded = FoldedSeizureNet(model.variant, model.n_ch)
    for block, conv in zip(model.blocks, folded.convs, strict=True):
        bn = block.bn
        inv = bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps)
        weight = block.conv.weight.double() * inv[:, None, None]
        bias = bn.bias.double() + (block.conv.bias.double() - bn.running_mean.double()) * inv
        conv.weight.copy_(weight.float())
        conv.bias.copy_(bias.float())
    folded.fc.weight.copy_(model.fc.weight)
    folded.fc.bias.copy_(model.fc.bias)
    return folded.eval()
