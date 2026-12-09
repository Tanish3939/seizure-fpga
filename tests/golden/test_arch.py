"""Tests for seizure.golden.arch: N9's layer table, shared by every model (H4)."""

from __future__ import annotations

import pytest

import seizure.config as config
from seizure.golden.arch import (
    ARCH_IDS,
    HEAD_CHANNELS,
    HEAD_LENGTH,
    HEAD_SHIFT,
    VARIANT_LAYERS,
    arch_layers,
    conv_out_len,
    layer_lengths,
    variant_name,
)
from seizure.models.cnn import arch_stats


def test_the_table_is_n9s() -> None:
    assert VARIANT_LAYERS == {
        "v0": ((16, 7, 2, 1, 2), (32, 5, 2, 1, 2), (32, 3, 1, 1, 1)),
        "v1": ((16, 7, 2, 1, 2), (32, 5, 2, 1, 2), (32, 5, 1, 4, 1)),
        "v2": ((16, 31, 2, 1, 2), (32, 5, 2, 1, 2), (32, 3, 1, 1, 1)),
    }
    assert ARCH_IDS == {"v0": 0, "v1": 1, "v2": 2}
    assert config.VARIANT_LAYERS is VARIANT_LAYERS  # one table for config, models and blob


def test_arch_ids_round_trip() -> None:
    for name, number in ARCH_IDS.items():
        assert variant_name(number) == name
        assert [tuple(layer) for layer in arch_layers(number)] == list(VARIANT_LAYERS[name])
    for bad in (3, -1, 255):
        with pytest.raises(ValueError, match="unknown arch_id"):
            variant_name(bad)


@pytest.mark.parametrize("arch_id", [0, 1, 2])
def test_every_variant_ends_on_the_head_size(arch_id: int) -> None:
    # N9: 512 samples -> conv1 pool 128 -> conv2 pool 32 -> conv3 32 -> 5-bit average.
    lengths = layer_lengths(arch_id, 512)
    assert lengths[0] == (256, 128)
    assert lengths[1] == (64, 32)
    assert lengths[2] == (32, 32)
    assert arch_layers(arch_id)[-1].out == HEAD_CHANNELS
    assert HEAD_LENGTH == 1 << HEAD_SHIFT == 32


def test_same_padding_of_n5() -> None:
    v1 = arch_layers(1)
    assert [layer.pad for layer in v1] == [3, 2, 8]  # dil × (k - 1) / 2
    assert arch_layers(2)[0].pad == 15
    assert conv_out_len(32, v1[2]) == 32


def test_lengths_agree_with_the_model_statistics() -> None:
    for name, number in ARCH_IDS.items():
        pooled = tuple(length for _, length in layer_lengths(number, 512))
        assert arch_stats(name, 4, 512).lengths == pooled
