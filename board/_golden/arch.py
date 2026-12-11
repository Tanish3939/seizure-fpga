"""The network variants the accelerator knows (N9, H4): one table for every model.

``seizure.config``, ``seizure.models.cnn``, the integer golden model and the profile blob
all read the layer stacks from here, and Phase 7 generates the HLS parameter header from
them. A variant's ``arch_id`` is the number H4 stores in a profile: v0 = 0, v1 = 1,
v2 = 2. The stacks are part of the contract (R10): changing one changes the meaning of
every profile with that ``arch_id``.

Standard library only, so the board copy (``make deploy``) needs nothing else.
"""

from __future__ import annotations

from typing import NamedTuple

__all__ = [
    "ALLOWED_N_CHANNELS",
    "ARCH_IDS",
    "HEAD_CHANNELS",
    "HEAD_LENGTH",
    "HEAD_SHIFT",
    "HW_VERSION",
    "N_CLASSES",
    "VARIANT_LAYERS",
    "Layer",
    "arch_layers",
    "conv_out_len",
    "layer_lengths",
    "variant_name",
]

#: Channel counts the accelerator accepts (H1 ``n_channels``, H4 word 4).
ALLOWED_N_CHANNELS = (2, 4, 6, 8)

#: The accelerator's ``hw_version`` register (H1): 0x0001_0000 for this contract, bumped
#: with any change to it (R10). Phase 7 compiles it into the IP; the driver checks it.
HW_VERSION = 0x0001_0000

#: Width and time length that conv3 must produce: the head averages 32 samples with a
#: 5-bit shift (N6), FEATURES returns g[0..31] (H2) and the FC weights are [2][32] (H4).
HEAD_CHANNELS = 32
HEAD_LENGTH = 32
HEAD_SHIFT = 5
#: Two logits, z0 (interictal) and z1 (preictal); the score is z1 - z0 (N6).
N_CLASSES = 2

#: Layer stacks of the network variants, (out, k, stride, dilation, pool) per layer (N9).
VARIANT_LAYERS: dict[str, tuple[tuple[int, int, int, int, int], ...]] = {
    "v0": ((16, 7, 2, 1, 2), (32, 5, 2, 1, 2), (32, 3, 1, 1, 1)),
    "v1": ((16, 7, 2, 1, 2), (32, 5, 2, 1, 2), (32, 5, 1, 4, 1)),
    "v2": ((16, 31, 2, 1, 2), (32, 5, 2, 1, 2), (32, 3, 1, 1, 1)),
}

#: The blob's ``arch_id`` of each variant (H4).
ARCH_IDS: dict[str, int] = {"v0": 0, "v1": 1, "v2": 2}


class Layer(NamedTuple):
    """One convolution layer: output channels, kernel, stride, dilation and pool size."""

    out: int
    k: int
    stride: int
    dilation: int
    pool: int

    @property
    def pad(self) -> int:
        """'Same' padding, ``dil × (k - 1) / 2`` (N5)."""
        return self.dilation * (self.k - 1) // 2


def variant_name(arch_id: int) -> str:
    """The variant whose ``arch_id`` this is; ``ValueError`` for an unknown id."""
    for name, number in ARCH_IDS.items():
        if number == arch_id:
            return name
    raise ValueError(f"unknown arch_id {arch_id!r}; known: {sorted(ARCH_IDS.values())}")


def arch_layers(arch_id: int) -> tuple[Layer, Layer, Layer]:
    """The three layers of the variant with this ``arch_id``."""
    stack = tuple(Layer(*layer) for layer in VARIANT_LAYERS[variant_name(arch_id)])
    if len(stack) != 3:
        raise ValueError(f"arch_id {arch_id} has {len(stack)} layers; the network has 3")
    return stack  # type: ignore[return-value]


def conv_out_len(length: int, layer: Layer) -> int:
    """Output length of one convolution with 'same' padding, before pooling (N5)."""
    span = layer.dilation * (layer.k - 1)
    return (length + 2 * layer.pad - span - 1) // layer.stride + 1


def layer_lengths(arch_id: int, window: int) -> tuple[tuple[int, int], ...]:
    """``(conv length, length after pooling)`` of each layer for a ``window``-sample input.

    Pooling keeps ``length // pool`` values and drops any remainder (N5).
    """
    out = []
    length = window
    for layer in arch_layers(arch_id):
        conv = conv_out_len(length, layer)
        length = conv // layer.pool
        out.append((conv, length))
    return tuple(out)
