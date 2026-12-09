"""Tests for seizure.models.fold_bn: BatchNorm folding (Task 5.1, N8)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from seizure.models.cnn import conv_linear_parameters
from seizure.models.fold_bn import FoldedSeizureNet, fold


@pytest.mark.parametrize(("variant", "n_ch"), [("v0", 4), ("v1", 8), ("v2", 2), ("v1", 6)])
def test_folded_outputs_match_within_1e_5(make_fp32, x8_batches, variant: str, n_ch: int) -> None:
    # SPEC.md, Task 5.1: outputs match the unfolded model in eval mode within 1e-5.
    model = make_fp32(variant, n_ch, seed=n_ch)
    folded = fold(model)
    x = x8_batches(n_ch, count=1, size=64)[0]
    with torch.no_grad():
        expected, got = model(x), folded(x)
        assert torch.max(torch.abs(expected - got)).item() <= 1e-5
        assert torch.equal(folded.score(x), got[:, 1] - got[:, 0])


def test_the_formula_of_n8(make_fp32) -> None:
    model = make_fp32("v1", 4, seed=3)
    folded = fold(model)
    block, conv = model.blocks[1], folded.convs[1]
    bn = block.bn
    inv = bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps)
    w = block.conv.weight.double() * inv[:, None, None]
    b = bn.bias.double() + (block.conv.bias.double() - bn.running_mean.double()) * inv
    assert torch.equal(conv.weight, w.float())
    assert torch.equal(conv.bias, b.float())
    assert torch.equal(folded.fc.weight, model.fc.weight)


def test_folding_changes_nothing_else(make_fp32) -> None:
    model = make_fp32("v1", 4, seed=4).train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    folded = fold(model)
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)  # running stats untouched
    assert isinstance(folded, FoldedSeizureNet) and not folded.training
    assert not any(isinstance(m, nn.BatchNorm1d) for m in folded.modules())
    assert conv_linear_parameters(folded) == conv_linear_parameters(model)
    assert folded.pools == (2, 2, 1)


def test_folded_network_checks_its_channels() -> None:
    with pytest.raises(ValueError, match="n_ch"):
        FoldedSeizureNet("v1", 3)
    assert np.isclose(sum(p.numel() for p in FoldedSeizureNet("v1", 8).parameters()), 8722)
