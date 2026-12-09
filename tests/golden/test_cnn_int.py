"""Tests for seizure.golden.cnn_int: the integer CNN of N5-N7 (Task 5.5, R13)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from seizure.golden.blob import Profile, expected_shapes
from seizure.golden.cnn_int import (
    KEYS,
    Int32RangeError,
    _exact_matmul,
    infer,
    infer_batch,
    infer_ref,
)


def _zero_profile(filter_coeffs: np.ndarray, arch_id: int = 1, n_channels: int = 4) -> Profile:
    weight_shapes, bias_shapes = expected_shapes(arch_id, n_channels)
    return Profile(
        1001,
        n_channels,
        arch_id,
        3,
        (0, 0, 0),
        0,
        filter_coeffs,
        tuple(np.zeros(s, np.int64) for s in weight_shapes),
        tuple(np.zeros(s, np.int64) for s in bias_shapes),
    )


def test_batch_equals_the_reference_on_500_windows(make_profile) -> None:
    # SPEC.md, Task 5.5: infer_batch == infer_ref on 500 random windows across 3 profiles.
    rng = np.random.default_rng(55)
    profiles = [make_profile(rng, 0, 4), make_profile(rng, 1, 8), make_profile(rng, 2, 2)]
    for p, n in zip(profiles, (167, 167, 166), strict=True):
        x = rng.integers(-128, 128, (n, p.n_channels, 512))
        batch = infer_batch(p, x)
        for i in range(n):
            ref = infer_ref(p, x[i])
            for key in KEYS[:-1]:
                assert np.array_equal(ref[key], batch[key][i]), (p.arch_id, i, key)
            assert ref["score"] == batch["score"][i]
        # The windows exercise the arithmetic: neither all zero nor all saturated.
        for key in ("conv1", "conv2", "conv3", "g"):
            inner = np.mean((batch[key] > 0) & (batch[key] < 255))
            assert inner > 0.1, (p.arch_id, key, inner)


def test_saturation_and_large_inputs(make_profile) -> None:
    rng = np.random.default_rng(56)
    p = make_profile(rng, 1, 4, shifts=(4, 6, 6), weight_std=90.0, bias_max=1 << 20)
    x = np.concatenate(
        [
            np.full((2, 4, 512), 127),
            np.full((2, 4, 512), -128),
            rng.integers(-128, 128, (16, 4, 512)),
        ]
    )
    batch = infer_batch(p, x)
    assert (batch["conv1"] == 255).any() and (batch["conv1"] == 0).any()
    for i in range(x.shape[0]):
        ref = infer_ref(p, x[i])
        assert all(np.array_equal(ref[k], batch[k][i]) for k in KEYS[:-1])
        assert ref["score"] == batch["score"][i]


def test_hand_checked_example(filter_coeffs) -> None:
    # Every value below is worked out by hand from N5 and N6 (v1, 4 channels).
    p = _zero_profile(filter_coeffs)
    w = [np.array(a) for a in p.weights]
    b = [np.array(a) for a in p.biases]
    b[0][:] = 1000  # conv1: no weights, so acc = 1000; (1000 + 4) >> 3 = 125
    w[1][:] = 1  # conv2: every tap 1 over 16 channels of 125
    w[2][:, :, 0] = 1  # conv3: only tap 0, input index t - 8
    b[2][:] = 8
    w[3][0, :] = 1
    w[3][1, :] = -1
    b[3][:] = (10, 20)
    p = replace(p, shifts=(3, 6, 4), weights=tuple(w), biases=tuple(b))
    x = np.random.default_rng(0).integers(-128, 128, (4, 512))
    out = infer(p, x)
    assert np.all(out["conv1"] == 125) and out["conv1"].shape == (16, 128)
    # conv2 before pooling: t = 0 sees 3 taps (6000 -> 94), t = 1..62 all 5 (10000 -> 156),
    # t = 63 sees 4 (8000 -> 125); each pool of 2 holds a 156.
    assert np.all(out["conv2"] == 156) and out["conv2"].shape == (32, 32)
    # conv3: for t < 8 the tap reads padding, so acc = 8 -> 1; else 8 + 32 x 156 = 5000
    # -> 313, saturated to 255.
    assert np.array_equal(out["conv3"], np.tile([1] * 8 + [255] * 24, (32, 1)))
    # g = (8 x 1 + 24 x 255 + 16) >> 5 = 192.
    assert np.all(out["g"] == 192)
    assert out["z"].tolist() == [10 + 32 * 192, 20 - 32 * 192]
    assert out["score"] == -12278
    ref = infer_ref(p, x)
    assert ref["score"] == -12278 and np.array_equal(ref["conv3"], out["conv3"])


def test_stride_padding_and_pooling_of_one_tap(filter_coeffs) -> None:
    p = _zero_profile(filter_coeffs)
    w = [np.array(a) for a in p.weights]
    w[0][0, 1, 0] = 1  # output 0 reads channel 1 at index 2t + 0 - 3 (stride 2, pad 3)
    p = replace(p, weights=tuple(w))
    x = np.zeros((4, 512), dtype=np.int64)
    x[1] = np.arange(512) % 100
    x[0] = 99  # another channel, which this weight ignores
    conv = np.array([x[1, 2 * t - 3] if 2 * t - 3 >= 0 else 0 for t in range(256)])
    expected = conv.reshape(128, 2).max(axis=1)
    out = infer(p, x)
    assert np.array_equal(out["conv1"][0], expected)
    assert not out["conv1"][1:].any()


def test_single_window_matches_the_batch(make_profile) -> None:
    rng = np.random.default_rng(57)
    p = make_profile(rng, 1, 6)
    x = rng.integers(-128, 128, (3, 6, 512)).astype(np.int8)
    batch = infer_batch(p, x, chunk=2)
    for i in range(3):
        one = infer(p, x[i])
        assert isinstance(one["score"], int)
        assert all(np.array_equal(one[k], batch[k][i]) for k in KEYS[:-1])
        assert one["score"] == batch["score"][i]
    assert [batch[k].shape for k in KEYS] == [
        (3, 16, 128),
        (3, 32, 32),
        (3, 32, 32),
        (3, 32),
        (3, 2),
        (3,),
    ]


def test_accumulators_outside_int32_are_refused(filter_coeffs) -> None:
    # N7: valid profiles cannot overflow; the golden model asserts it anyway.
    p = _zero_profile(filter_coeffs)
    w = [np.array(a) for a in p.weights]
    b = [np.array(a) for a in p.biases]
    w[0][:] = 127
    b[0][:] = (1 << 31) - 1
    big = replace(p, weights=tuple(w), biases=tuple(b))
    x = np.full((1, 4, 512), 127)
    with pytest.raises(Int32RangeError, match="conv1"):
        infer_batch(big, x)
    with pytest.raises(Int32RangeError, match="conv1"):
        infer_ref(big, x[0])
    # The FC logits are checked too: g = 255 everywhere with weights 127 and a big bias.
    w = [np.array(a) for a in p.weights]
    b = [np.array(a) for a in p.biases]
    b[2][:] = 255
    w[3][:] = 127
    b[3][:] = (1 << 31) - 1
    head = replace(p, weights=tuple(w), biases=tuple(b))
    with pytest.raises(Int32RangeError, match="FC"):
        infer_batch(head, x)
    with pytest.raises(Int32RangeError, match="FC"):
        infer_ref(head, x[0])


def test_exact_matmul_is_exact_beyond_float64() -> None:
    a = np.array([[1 << 40, 3]], dtype=np.int64)
    b = np.array([[1 << 20], [5]], dtype=np.int64)
    assert _exact_matmul(a, b).tolist() == [[(1 << 60) + 15]]  # the int64 path
    rng = np.random.default_rng(58)
    a = rng.integers(-128, 128, (50, 80))
    b = rng.integers(-127, 128, (80, 7))
    assert np.array_equal(_exact_matmul(a, b), a @ b)  # the float64 path


def test_inputs_are_checked(make_profile) -> None:
    p = make_profile(np.random.default_rng(59), 1, 4)
    with pytest.raises(ValueError, match="channels"):
        infer(p, np.zeros((8, 512), np.int8))
    with pytest.raises(TypeError, match="integers"):
        infer(p, np.zeros((4, 512), np.float32))
    with pytest.raises(ValueError, match="int8"):
        infer(p, np.full((4, 512), 128))
    with pytest.raises(ValueError, match="shape"):
        infer_batch(p, np.zeros((4, 512), np.int8))
    with pytest.raises(ValueError, match="window length"):
        infer(p, np.zeros((4, 256), np.int8))


def test_an_empty_batch(make_profile) -> None:
    p = make_profile(np.random.default_rng(60), 1, 4)
    out = infer_batch(p, np.zeros((0, 4, 512), np.int8))
    assert [out[k].shape for k in KEYS] == [
        (0, 16, 128),
        (0, 32, 32),
        (0, 32, 32),
        (0, 32),
        (0, 2),
        (0,),
    ]
