"""Tests for seizure.models.cnn: shapes and parameter counts against N9 (Task 4.2)."""

from __future__ import annotations

import pytest
import torch

from seizure.config import load_config
from seizure.models.cnn import (
    SeizureNet1D,
    arch_stats,
    batchnorm_parameters,
    conv_linear_parameters,
    variant_layers,
)

WINDOW = 512

#: N9's table (4 channels): parameters, weight bytes, MACs, receptive field in samples.
N9 = {
    "v0": (6_226, 6_144, 376_896, 65),
    "v1": (8_274, 8_192, 442_432, 289),
    "v2": (7_762, 7_680, 770_112, 89),
}
#: N9: "With 8 channels, v1 has 8,722 parameters."
N9_V1_8CH = 8_722

#: Every intermediate shape, batch dimension dropped. N9 lists v1's: 4×512 → conv1
#: 16×256 → pool 16×128 → conv2 32×64 → pool 32×32 → conv3 32×32 → GAP 32 → FC 2. v0 and
#: v2 keep the same lengths (conv3 has stride 1 and "same" padding in every variant).
SHAPES = [
    ("conv1", (16, 256)),
    ("pool1", (16, 128)),
    ("conv2", (32, 64)),
    ("pool2", (32, 32)),
    ("conv3", (32, 32)),
    ("gap", (32,)),
    ("fc", (2,)),
]


@pytest.mark.parametrize("n_ch", [4, 8])
@pytest.mark.parametrize("variant", ["v0", "v1", "v2"])
def test_every_intermediate_shape_matches_n9(variant: str, n_ch: int) -> None:
    model = SeizureNet1D(variant, n_ch).eval()
    shapes = model.trace_shapes(torch.zeros(3, n_ch, WINDOW))
    assert shapes == [("input", (n_ch, WINDOW)), *SHAPES]


@pytest.mark.parametrize("variant", ["v0", "v1", "v2"])
def test_parameter_counts_match_n9_exactly(variant: str) -> None:
    params, weight_bytes, macs, receptive = N9[variant]
    model = SeizureNet1D(variant, 4)
    assert conv_linear_parameters(model) == params
    stats = arch_stats(variant, 4, WINDOW)
    assert (stats.parameters, stats.weight_bytes, stats.macs, stats.receptive_field) == (
        params,
        weight_bytes,
        macs,
        receptive,
    )
    assert stats.lengths == (128, 32, 32)


def test_eight_channel_v1_has_n9s_count() -> None:
    assert conv_linear_parameters(SeizureNet1D("v1", 8)) == N9_V1_8CH
    assert arch_stats("v1", 8, WINDOW).parameters == N9_V1_8CH


@pytest.mark.parametrize("n_ch", [2, 4, 6, 8])
@pytest.mark.parametrize("variant", ["v0", "v1", "v2"])
def test_formulas_match_the_network(variant: str, n_ch: int) -> None:
    model = SeizureNet1D(variant, n_ch)
    stats = arch_stats(variant, n_ch, WINDOW)
    assert conv_linear_parameters(model) == stats.parameters
    weights = sum(
        m.weight.numel()
        for m in model.modules()
        if isinstance(m, (torch.nn.Conv1d, torch.nn.Linear))
    )
    assert weights == stats.weight_bytes


@pytest.mark.parametrize("variant", ["v0", "v1", "v2"])
def test_batchnorm_adds_two_parameters_per_channel(variant: str) -> None:
    # O5 / decision D44: N9 counts the folded network; BatchNorm's scale and shift come on top.
    model = SeizureNet1D(variant, 4)
    assert batchnorm_parameters(model) == 2 * (16 + 32 + 32) == 160
    total = sum(p.numel() for p in model.parameters())
    assert total == N9[variant][0] + 160


def test_layers_are_the_configs_layers(default_config_path) -> None:
    cfg = load_config(default_config_path)
    assert variant_layers(cfg.model.variant) == cfg.model.layers
    model = SeizureNet1D(cfg.model.variant, cfg.n_channels)
    for block, layer in zip(model.blocks, cfg.model.layers, strict=True):
        conv = block.conv
        assert conv.bias is not None
        assert (conv.out_channels, conv.kernel_size[0], conv.stride[0], conv.dilation[0]) == (
            layer.out,
            layer.k,
            layer.stride,
            layer.dilation,
        )
        assert conv.padding[0] == layer.dilation * (layer.k - 1) // 2
        assert isinstance(block.pool, torch.nn.MaxPool1d) == (layer.pool > 1)


def test_score_is_the_logit_difference() -> None:
    torch.manual_seed(0)
    model = SeizureNet1D("v1", 4).eval()
    x = torch.randint(-128, 128, (5, 4, WINDOW)).float()
    z = model(x)
    assert z.shape == (5, 2)
    assert torch.equal(model.score(x), z[:, 1] - z[:, 0])


def test_unknown_variants_and_channel_counts_are_refused() -> None:
    with pytest.raises(ValueError, match="unknown variant"):
        SeizureNet1D("v9", 4)
    with pytest.raises(ValueError, match="n_ch"):
        SeizureNet1D("v1", 5)
