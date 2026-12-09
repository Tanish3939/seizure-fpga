"""Fixtures for the golden-model tests: random profiles with the configured filter."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from seizure.config import load_config
from seizure.golden.blob import Profile, expected_shapes
from seizure.golden.filter_coeffs import design_sos, quantize_sos

MakeProfile = Callable[..., Profile]


@pytest.fixture(scope="session")
def filter_coeffs(default_config_path: Path) -> np.ndarray:
    """The integer filter coefficients of the default config (N3)."""
    cfg = load_config(default_config_path)
    return quantize_sos(design_sos(cfg), cfg.filter.coef_frac_bits)


@pytest.fixture(scope="session")
def make_profile(filter_coeffs: np.ndarray) -> MakeProfile:
    """A factory of random, valid profiles.

    Weights are rounded normal values clipped to [-127, 127], biases uniform. The default
    shifts keep most activations of random int8 input between 0 and 255.
    """

    def make(
        rng: np.random.Generator,
        arch_id: int = 1,
        n_channels: int = 4,
        *,
        shifts: tuple[int, int, int] = (9, 11, 11),
        input_shift: int = 3,
        weight_std: float = 40.0,
        bias_max: int = 2000,
        alert: int = 0,
        profile_id: int = 1001,
    ) -> Profile:
        weight_shapes, bias_shapes = expected_shapes(arch_id, n_channels)
        weights = tuple(
            np.clip(np.rint(rng.normal(0.0, weight_std, s)), -127, 127).astype(np.int64)
            for s in weight_shapes
        )
        biases = tuple(rng.integers(-bias_max, bias_max + 1, s) for s in bias_shapes)
        return Profile(
            profile_id,
            n_channels,
            arch_id,
            input_shift,
            shifts,
            alert,
            filter_coeffs,
            weights,
            biases,
        )

    return make
