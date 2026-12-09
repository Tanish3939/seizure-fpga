"""Fixtures for the model tests: FP32 networks with BatchNorm statistics like trained ones."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import torch

from seizure.models.cnn import SeizureNet1D


@pytest.fixture(scope="session")
def make_fp32() -> Callable[..., SeizureNet1D]:
    """A factory of eval-mode networks with random BatchNorm scales, shifts and statistics."""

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


@pytest.fixture(scope="session")
def x8_batches() -> Callable[..., list[torch.Tensor]]:
    """Random integer windows, as float32 x8 tensors."""

    def make(n_ch: int, count: int = 3, size: int = 32, seed: int = 0) -> list[torch.Tensor]:
        rng = np.random.default_rng(seed)
        return [
            torch.from_numpy(rng.integers(-128, 128, (size, n_ch, 512)).astype(np.float32))
            for _ in range(count)
        ]

    return make
