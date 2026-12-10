"""Fixtures for the Phase 6 unit tests: FP32 networks with BatchNorm statistics."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from seizure.models.cnn import SeizureNet1D


@pytest.fixture(scope="session")
def make_fp32() -> Callable[..., SeizureNet1D]:
    """A factory of eval-mode networks with random BatchNorm scales, shifts and statistics
    (as ``tests/models``' fixture of the same name)."""

    def make(variant: str = "v1", n_ch: int = 4, seed: int = 0) -> SeizureNet1D:
        torch.manual_seed(seed)
        model = SeizureNet1D(variant, n_ch)
        with torch.no_grad():
            for block in model.blocks:
                bn = block.bn
                bn.weight.uniform_(0.5, 2.0)
                bn.bias.uniform_(-1.0, 1.0)
                bn.running_mean.uniform_(-2.0, 2.0)
                bn.running_var.uniform_(0.2, 5.0)
        return model.eval()

    return make
