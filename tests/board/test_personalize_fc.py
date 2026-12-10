"""The on-board FC refit and blob patcher (SPEC.md, Task 6.5; stretch goal G7).

``board/personalize_fc.py`` runs on the board with NumPy only. Here its logistic regression
is checked against scikit-learn's, its integer FC layer against an independent
quantisation of that reference, and its patched blob against the original: only the FC
section and the CRC may differ.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from seizure.config import load_config
from seizure.golden.blob import Profile, expected_shapes, pack, unpack
from seizure.golden.cnn_int import infer_batch
from seizure.golden.filter_coeffs import design_sos, quantize_sos

S_G = 2.0**-6  # an FC input scale, as conv3's activation scale would be
L2 = 1.0e-2


@pytest.fixture(scope="module")
def pfc(repo_root: Path):
    """``board/personalize_fc.py`` as the board imports it: a module of its own."""
    path = repo_root / "board" / "personalize_fc.py"
    spec = importlib.util.spec_from_file_location("board_personalize_fc", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


@pytest.fixture(scope="module")
def blob(default_config_path: Path) -> bytes:
    """A valid v1, 4-channel profile with random weights."""
    cfg = load_config(default_config_path)
    rng = np.random.default_rng(7)
    weight_shapes, bias_shapes = expected_shapes(1, 4)
    weights = tuple(
        np.clip(np.rint(rng.normal(0.0, 40.0, s)), -127, 127).astype(np.int64)
        for s in weight_shapes
    )
    biases = tuple(rng.integers(-2000, 2001, s) for s in bias_shapes)
    coeffs = quantize_sos(design_sos(cfg), cfg.filter.coef_frac_bits)
    return pack(Profile(1102, 4, 1, 3, (9, 11, 11), 0, coeffs, weights, biases))


def _features(seed: int, n: int = 600) -> tuple[np.ndarray, np.ndarray]:
    """FEATURES-mode vectors: uint8 head activations, preictal ones larger in some channels."""
    rng = np.random.default_rng(seed)
    labels = (rng.uniform(size=n) < 0.3).astype(np.int64)  # unbalanced, as patients are
    g = rng.normal(60.0, 25.0, (n, 32))
    g[labels == 1, :8] += 30.0
    g[labels == 1, 8:12] -= 20.0
    return np.clip(np.rint(g), 0, 255).astype(np.int64), labels


def _reference(g: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, float]:
    """scikit-learn's L2 logistic regression with balanced class weights: its objective is
    the board's divided by the L2 weight (C = 1 / l2), with an unpenalised intercept. Its
    Newton-Cholesky solver reaches machine precision; L-BFGS stops near 1e-4."""
    model = LogisticRegression(
        C=1.0 / L2, class_weight="balanced", tol=1e-12, max_iter=1000, solver="newton-cholesky"
    )
    model.fit(g * S_G, labels)
    return model.coef_[0].astype(np.float64), float(model.intercept_[0])


def _quantise(w: np.ndarray, b: float) -> tuple[np.ndarray, np.ndarray, int]:
    """The SPEC's rule, written out again: S_W = 2^-f with the largest f that keeps
    max|W| / S_W <= 127, W = [-w/2, w/2], biases at S_W · S_g."""
    fc = np.stack([-w / 2, w / 2])
    f = 0
    while np.max(np.abs(fc)) * 2.0 ** (f + 1) <= 127:
        f += 1
    while np.max(np.abs(fc)) * 2.0**f > 127:
        f -= 1
    weights = np.rint(fc * 2.0**f).astype(np.int64)
    biases = np.rint(np.array([-b / 2, b / 2]) * 2.0**f / S_G).astype(np.int64)
    return weights, biases, f


def test_the_fit_is_scikit_learns(pfc) -> None:
    g, labels = _features(1)
    w, b, iterations = pfc.fit_logistic(g * S_G, labels, l2=L2)
    w_ref, b_ref = _reference(g, labels)
    np.testing.assert_allclose(w, w_ref, rtol=1e-8, atol=1e-10)
    assert b == pytest.approx(b_ref, rel=1e-8, abs=1e-10)
    assert iterations < 50


def test_the_integer_fc_layer_matches_a_host_reimplementation(pfc) -> None:
    g, labels = _features(2)
    w, b, _ = pfc.fit_logistic(g * S_G, labels, l2=L2)
    weights, biases, f = pfc.quantize_fc(w, b, S_G)
    w_ref, b_ref = _reference(g, labels)
    ref_weights, ref_biases, ref_f = _quantise(w_ref, b_ref)
    assert f == ref_f
    np.testing.assert_array_equal(weights, ref_weights)
    np.testing.assert_array_equal(biases, ref_biases)
    largest = int(np.abs(weights).max())
    assert largest <= 127 and largest > 63  # the largest f: one more bit would overflow
    np.testing.assert_array_equal(weights[0], -weights[1])


def test_only_the_fc_section_and_the_crc_change(pfc, blob: bytes) -> None:
    g, labels = _features(3)
    loaded: list[bytes] = []
    fit = pfc.personalize_fc(blob, g, labels, s_g=S_G, l2=L2, load=loaded.append)
    patched = fit.blob
    assert loaded == [patched]
    assert len(patched) == len(blob)
    tail = 4 * (pfc.FC_WEIGHT_WORDS + pfc.FC_BIAS_WORDS + 1)  # 16 + 2 words, then the CRC
    assert pfc.FC_WEIGHT_WORDS == 16 and pfc.FC_BIAS_WORDS == 2
    assert patched[:-tail] == blob[:-tail]
    differs = [i for i in range(len(blob)) if blob[i] != patched[i]]
    assert differs and min(differs) >= len(blob) - tail
    assert int.from_bytes(patched[-4:], "little") == zlib.crc32(patched[:-4])
    before, after = unpack(blob), unpack(patched)  # the patched blob validates (H4)
    for i in range(3):
        np.testing.assert_array_equal(after.weights[i], before.weights[i])
        np.testing.assert_array_equal(after.biases[i], before.biases[i])
    np.testing.assert_array_equal(after.weights[3], fit.weights)
    np.testing.assert_array_equal(after.biases[3], fit.biases)
    assert (after.profile_id, after.shifts, after.input_shift) == (
        before.profile_id,
        before.shifts,
        before.input_shift,
    )
    fc_weights, fc_biases = pfc.fc_section(patched)
    np.testing.assert_array_equal(fc_weights, fit.weights)
    np.testing.assert_array_equal(fc_biases, fit.biases)


def test_the_patched_profile_scores_the_logit(pfc, blob: bytes) -> None:
    """The golden model's score of a window is the refit logit of its head vector g, in
    units of S_W · S_g, up to the rounding of the weights and biases."""
    g, labels = _features(4)
    fit = pfc.personalize_fc(blob, g, labels, s_g=S_G, l2=L2)
    profile = unpack(fit.blob)
    x = np.random.default_rng(5).integers(-128, 128, (16, 4, 512))
    out = infer_batch(profile, x)
    head = out["g"].astype(np.float64)
    s_w = 2.0**-fit.frac_bits
    logit = head * S_G @ fit.w + fit.b
    # W1 - W0 = 2 rint(w / 2 S_W) is within one step of w / S_W, and so is b1 - b0.
    bound = s_w * S_G * (head.sum(axis=1) + 1.0)
    assert np.all(np.abs(out["score"] * s_w * S_G - logit) <= bound)
    np.testing.assert_array_equal(
        out["score"],
        head.astype(np.int64) @ (fit.weights[1] - fit.weights[0]) + (fit.biases[1] - fit.biases[0]),
    )


def test_bad_inputs_are_refused(pfc, blob: bytes) -> None:
    g, labels = _features(6)
    with pytest.raises(pfc.FcPatchError, match="both classes"):
        pfc.fit_logistic(g * S_G, np.zeros_like(labels), l2=L2)
    with pytest.raises(pfc.FcPatchError, match="0 .interictal. or 1"):
        pfc.fit_logistic(g * S_G, labels + 1, l2=L2)
    with pytest.raises(pfc.FcPatchError, match="unsigned 8-bit"):
        pfc.personalize_fc(blob, g + 300, labels, s_g=S_G, l2=L2)
    with pytest.raises(pfc.FcPatchError, match="power of two"):
        pfc.quantize_fc(np.ones(32), 0.0, 0.03)
    broken = blob[:-1] + bytes([blob[-1] ^ 0xFF])
    with pytest.raises(pfc.FcPatchError, match="CRC"):
        pfc.patch_fc(broken, np.zeros((2, 32), dtype=np.int64), np.zeros(2, dtype=np.int64))
    with pytest.raises(pfc.FcPatchError, match="-127, 127"):
        pfc.patch_fc(blob, np.full((2, 32), 128), np.zeros(2, dtype=np.int64))
    assert math.isfinite(pfc.fit_logistic(g * S_G, labels, l2=L2)[1])
