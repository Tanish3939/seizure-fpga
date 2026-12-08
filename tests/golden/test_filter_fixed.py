"""Tests for seizure.golden.filter_fixed (Tasks 3.2 and 3.3).

``filter_ref`` is the slow, obviously-correct reference (R13). Both ``filter_fast``
backends must equal it bit for bit.
"""

from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import seizure.golden.filter_fixed as ff
from seizure.config import load_config
from seizure.golden.filter_coeffs import design_sos, quantize_sos
from seizure.golden.filter_fixed import (
    N3_FORMAT,
    FilterFormat,
    StateRangeError,
    filter_fast,
    filter_ref,
    have_numba,
    reset_state,
    to_x8,
    to_y16,
)

N = 50_000  # Task 3.3: samples per test signal
FS = 256


@pytest.fixture(scope="module")
def cfg(default_config_path: Path):
    return load_config(default_config_path)


@pytest.fixture(scope="module")
def coeffs(cfg) -> np.ndarray:
    return quantize_sos(design_sos(cfg), cfg.filter.coef_frac_bits)


def task33_signals(seed: int) -> dict[str, np.ndarray]:
    """Task 3.3's inputs, 50,000 samples each."""
    rng = np.random.default_rng(seed)
    runs = rng.integers(1, 4096, size=N)
    levels = np.where(np.arange(runs.size) % 2 == 0, 32767, -32768)
    steps = np.repeat(levels, runs)[:N]
    impulses = np.zeros(N, dtype=np.int64)
    at = np.arange(500, N, 3000)
    impulses[at] = np.where(np.arange(at.size) % 2 == 0, 32767, -32768)
    t = np.arange(N) / FS
    return {
        "random": rng.integers(-32768, 32768, size=N),
        "full_scale_steps": steps,
        "impulses": impulses,
        "dc_plus": np.full(N, 32767),
        "dc_minus": np.full(N, -32767),
        "sine_60hz": np.round(32767 * np.sin(2 * np.pi * 60 * t)),
    }


@pytest.fixture(scope="module")
def signals(cfg) -> dict[str, np.ndarray]:
    return {k: v.astype(np.int16) for k, v in task33_signals(cfg.seed).items()}


@pytest.fixture(scope="module")
def fast_outputs(signals, coeffs) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Every signal as one channel of a single call, per backend."""
    x = np.stack(list(signals.values()))
    return {backend: filter_fast(x, coeffs, backend=backend) for backend in ff.BACKENDS}


# --------------------------------------------------------------- Task 3.3: fast == ref


def test_numba_is_available_on_the_host() -> None:
    assert have_numba(), "the numba backend must be tested on the host"


@pytest.mark.parametrize(
    "name", ["random", "full_scale_steps", "impulses", "dc_plus", "dc_minus", "sine_60hz"]
)
def test_fast_equals_reference_exactly(name: str, signals, coeffs, fast_outputs) -> None:
    y_ref, state_ref = filter_ref(signals[name].tolist(), coeffs)
    ch = list(signals).index(name)
    for backend, (y, state) in fast_outputs.items():
        assert y.dtype == np.int64
        assert y[ch].tolist() == y_ref, f"{backend} differs from filter_ref on {name}"
        assert state[ch].tolist() == state_ref, f"{backend} state differs on {name}"


def test_task33_signals_stay_far_from_the_state_bound(signals, coeffs) -> None:
    """D37: no int16 input comes near 2^37; the worst case is about 2^32.3."""
    peak = 0
    for name in signals:
        y, _ = filter_ref(signals[name][:8000].tolist(), coeffs)
        peak = max(peak, max(abs(v) for v in y))
    assert peak < 2**33


# ------------------------------------------------------------- Task 3.3: chunked == one


@pytest.mark.parametrize("backend", ff.BACKENDS)
def test_chunks_of_512_equal_one_call(backend: str, coeffs, rng: np.random.Generator) -> None:
    n = 512 * 40 + 300  # a short last chunk too
    x = rng.integers(-32768, 32768, size=(4, n)).astype(np.int16)
    whole, final = filter_fast(x, coeffs, backend=backend)
    state = reset_state(4)
    parts = []
    for lo in range(0, n, 512):
        y, state = filter_fast(x[:, lo : lo + 512], coeffs, state, backend=backend)
        parts.append(y)
    np.testing.assert_array_equal(np.concatenate(parts, axis=1), whole)
    np.testing.assert_array_equal(state, final)


def test_reference_chunks_equal_one_call(coeffs, rng: np.random.Generator) -> None:
    x = rng.integers(-32768, 32768, size=5000).tolist()
    whole, final = filter_ref(x, coeffs)
    state = None
    parts: list[int] = []
    for lo in range(0, len(x), 512):
        y, state = filter_ref(x[lo : lo + 512], coeffs, state)
        parts.extend(y)
    assert parts == whole
    assert state == final


# --------------------------------------------------------------- the N3 arithmetic itself

PASS = [1 << 24, 0, 0, 0, 0]  # a section that passes x through: y = x, states stay 0


def r24(p: int) -> int:
    """R(p) of N3 in exact rational arithmetic: floor(p / 2^24 + 1/2)."""
    return math.floor(Fraction(p, 2**24) + Fraction(1, 2))


def test_reference_follows_the_n3_equations() -> None:
    """One section, hand-computed: y = R(b0·x) + s1, s1 = R(b1·x - a1·y) + s2,
    s2 = R(b2·x - a2·y), with the first section's input x16 · 2^16."""
    sec = [12_345_678, -9_876_543, 5_555_555, -20_000_000, 9_000_000]
    s1, s2 = 123_456_789, -987_654_321
    y, state = filter_ref([1234, -32768], [sec, PASS, PASS], [[s1, s2], [0, 0], [0, 0]])
    b0, b1, b2, a1, a2 = sec
    expected = []
    for x16 in (1234, -32768):
        x = x16 * 2**16
        y0 = r24(b0 * x) + s1
        s1, s2 = r24(b1 * x - a1 * y0) + s2, r24(b2 * x - a2 * y0)
        expected.append(y0)
    assert y == expected
    assert state == [[s1, s2], [0, 0], [0, 0]]


@pytest.mark.parametrize("sign", [1, -1])
def test_reference_saturates_every_state_to_40_bits(sign: int) -> None:
    """y, s1 and s2 each clamp to [-2^39, 2^39 - 1]; s1 and s2 use the clamped y."""
    lo, hi = -(2**39), 2**39 - 1
    top = hi if sign > 0 else lo
    # y = R(b0·x) + s1 overflows: it clamps, and the clamped y feeds s1 and s2.
    sec = [1 << 24, 1 << 23, 1 << 24, -(1 << 24), 1 << 23]
    s1, s2 = sign * (2**39 - 10), sign * 2**38
    y, state = filter_ref([sign * 1000], [sec, PASS, PASS], [[s1, s2], [0, 0], [0, 0]])
    x = sign * 1000 * 2**16
    y0 = min(max(x + s1, lo), hi)
    assert y0 == top, "the test must drive y past the 40-bit range"
    new_s1 = min(max(r24((1 << 23) * x + (1 << 24) * y0) + s2, lo), hi)
    new_s2 = min(max(r24((1 << 24) * x - (1 << 23) * y0), lo), hi)
    assert new_s1 == top, "the test must drive s1 past the 40-bit range"
    assert y == [y0]
    assert state[0] == [new_s1, new_s2]
    # s2 alone: R(b2·x - a2·y) = 2y beyond the range clamps, while s1 = R(0) + s2 = 0.
    doubles = [0, 0, 0, 0, -(1 << 25)]
    _, state2 = filter_ref([0], [doubles, PASS, PASS], [[sign * (2**39 - 1), 0], [0, 0], [0, 0]])
    assert state2[0] == [0, top]


def test_reference_has_no_range_check() -> None:
    """filter_ref models the hardware for any state; only the int64 path is bounded."""
    st = [[2**39 - 1, -(2**39)], [0, 0], [0, 0]]
    y, _ = filter_ref([0, 0, 0], [[1 << 24, 0, 0, 0, 0], PASS, PASS], st)
    assert y[0] == 2**39 - 1


# ------------------------------------------------------------------ the D37 state bound


def test_format_of_the_default_config(cfg) -> None:
    fmt = FilterFormat.from_config(cfg)
    assert fmt == N3_FORMAT
    assert fmt.coef_bits == 26
    assert fmt.state_limit == 2**37
    assert (fmt.state_min, fmt.state_max) == (-(2**39), 2**39 - 1)


@pytest.mark.parametrize(
    "kwargs", [{"coef_frac": 0}, {"state_frac": 30}, {"state_bits": 64}, {"coef_frac": 40}]
)
def test_format_rejects_impossible_widths(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        FilterFormat(**kwargs)


@pytest.mark.parametrize("backend", ff.BACKENDS)
def test_initial_state_must_be_inside_the_bound(backend: str, coeffs) -> None:
    """Pass-through sections move a state along without growing it."""
    x = np.zeros((2, 4), dtype=np.int16)
    ok = reset_state(2)
    ok[1, 2, 0] = -(2**37 - 1)
    y, _ = filter_fast(x, [PASS] * 3, ok, backend=backend)
    assert y[1, 0] == -(2**37 - 1)
    bad = reset_state(2)
    bad[1, 2, 0] = 2**37
    with pytest.raises(StateRangeError, match="initial"):
        filter_fast(x, coeffs, bad, backend=backend)


@pytest.mark.parametrize("backend", ff.BACKENDS)
def test_growing_state_stops_at_the_bound(backend: str) -> None:
    """A double pole at z = 1 (a1 = -2.0, a2 = 1.0) integrates DC twice, so the state
    grows until it reaches 2^37. The int64 path refuses; the reference saturates."""
    unstable = [[1 << 24, 0, 0, -(1 << 25), 1 << 24], PASS, PASS]
    x = np.zeros((3, 2000), dtype=np.int16)
    x[1] = 1000
    with pytest.raises(StateRangeError, match=r"channel 1, sample \d+") as info:
        filter_fast(x, unstable, backend=backend)
    sample = int(str(info.value).split("sample ")[1].split(" ")[0])
    y_ref, _ = filter_ref([1000] * 2000, unstable)
    first = next(i for i, v in enumerate(y_ref) if abs(v) >= 2**37)
    assert sample <= first, "the bound must trip no later than y itself reaches it"
    assert max(abs(v) for v in y_ref) == 2**39 - 1, "the reference saturates instead"


def test_both_backends_trip_at_the_same_sample() -> None:
    unstable = [[1 << 24, 0, 0, -(1 << 25), 1 << 24], PASS, PASS]
    x = np.full((1, 2000), -700, dtype=np.int16)
    messages = []
    for backend in ff.BACKENDS:
        with pytest.raises(StateRangeError) as info:
            filter_fast(x, unstable, backend=backend)
        messages.append(str(info.value))
    assert messages[0] == messages[1]


# ------------------------------------------------------------------------- the interface


def test_state_is_not_modified_and_channels_are_independent(coeffs, rng) -> None:
    x = rng.integers(-32768, 32768, size=(3, 1000)).astype(np.int16)
    state = reset_state(3)
    state[:, 0, 0] = [10**9, -(10**9), 5]
    before = state.copy()
    y, new = filter_fast(x, coeffs, state)
    np.testing.assert_array_equal(state, before)
    assert new is not state
    for ch in range(3):
        y1, s1 = filter_fast(x[ch : ch + 1], coeffs, state[ch : ch + 1])
        np.testing.assert_array_equal(y1[0], y[ch])
        np.testing.assert_array_equal(s1[0], new[ch])


def test_empty_input(coeffs) -> None:
    state = reset_state(2)
    state[0, 1, 1] = 7
    y, new = filter_fast(np.zeros((2, 0), dtype=np.int16), coeffs, state)
    assert y.shape == (2, 0)
    np.testing.assert_array_equal(new, state)


def test_accepts_wider_integer_arrays_inside_int16(coeffs) -> None:
    x = np.array([[-32768, 0, 32767]], dtype=np.int32)
    np.testing.assert_array_equal(
        filter_fast(x, coeffs)[0], filter_fast(x.astype(np.int16), coeffs)[0]
    )


@pytest.mark.parametrize(
    ("x", "kwargs", "error", "match"),
    [
        (np.zeros(5, dtype=np.int16), {}, ValueError, "n_channels"),
        (np.zeros((1, 5)), {}, TypeError, "integers"),
        (np.array([[40000]], dtype=np.int32), {}, ValueError, "int16"),
        (np.zeros((2, 5), dtype=np.int16), {"state": reset_state(3)}, ValueError, "shape"),
        (np.zeros((1, 5), dtype=np.int16), {"backend": "cuda"}, ValueError, "backend"),
    ],
)
def test_fast_rejects_bad_input(coeffs, x, kwargs, error, match) -> None:
    with pytest.raises(error, match=match):
        filter_fast(x, coeffs, **kwargs)


@pytest.mark.parametrize(
    ("bad", "error"),
    [
        (np.zeros((3, 4), dtype=np.int64), ValueError),
        (np.zeros((3, 5)), TypeError),
        (np.full((3, 5), 2**25, dtype=np.int64), ValueError),
    ],
)
def test_coefficients_are_checked(bad: np.ndarray, error: type) -> None:
    with pytest.raises(error):
        filter_fast(np.zeros((1, 3), dtype=np.int16), bad)
    with pytest.raises((ValueError, TypeError)):
        filter_ref([0, 1], bad.tolist())


def test_reference_rejects_non_int16_samples(coeffs) -> None:
    with pytest.raises(ValueError, match="int16"):
        filter_ref([40000], coeffs)
    with pytest.raises(TypeError):
        filter_ref([1.5], coeffs)


def test_numpy_fallback_without_numba(monkeypatch, coeffs, rng) -> None:
    x = rng.integers(-32768, 32768, size=(2, 3000)).astype(np.int16)
    expected = filter_fast(x, coeffs, backend="numba")
    monkeypatch.setattr(ff, "numba", None)
    assert not have_numba()
    got = filter_fast(x, coeffs)  # picks NumPy
    np.testing.assert_array_equal(got[0], expected[0])
    np.testing.assert_array_equal(got[1], expected[1])
    with pytest.raises(RuntimeError, match="numba"):
        filter_fast(x, coeffs, backend="numba")


def test_reset_state() -> None:
    s = reset_state(4)
    assert s.shape == (4, 3, 2)
    assert s.dtype == np.int64
    assert not s.any()


# --------------------------------------------------------------------------------- N4


def ref_round_sat(v: int, s: int, bits: int) -> int:
    r = math.floor(Fraction(v, 2**s) + Fraction(1, 2))
    return min(max(r, -(2 ** (bits - 1))), 2 ** (bits - 1) - 1)


def test_to_y16_matches_reference(rng: np.random.Generator) -> None:
    y = rng.integers(-(2**39), 2**39, size=3000)
    y[:6] = [2**15, -(2**15), 3 * 2**15, -3 * 2**15, 2**39 - 1, -(2**39)]  # ties and limits
    out = to_y16(y)
    assert out.dtype == np.int16
    assert out.tolist() == [ref_round_sat(int(v), 16, 16) for v in y]
    assert to_y16(-(2**15)) == 0  # -0.5 rounds half up
    assert to_y16(3 * 2**15) == 2  # 1.5 -> 2
    assert to_y16([2**40]).tolist() == [32767]
    assert isinstance(to_y16(5 * 2**16), int)


@pytest.mark.parametrize("shift", range(16))
def test_to_x8_matches_reference(shift: int, rng: np.random.Generator) -> None:
    y16 = rng.integers(-32768, 32768, size=2000)
    y16[:2] = [-32768, 32767]
    out = to_x8(y16.astype(np.int16), shift)
    assert out.dtype == np.int8
    assert out.tolist() == [ref_round_sat(int(v), shift, 8) for v in y16]


def test_n4_rounds_in_two_steps() -> None:
    """y16 first, then x8: 2^15 rounds to y16 = 1, then to x8 = 1 at shift 1. One shift by
    17 would give 0. The risk table names this order as a classic mismatch."""
    assert to_x8(to_y16(2**15), 1) == 1
    assert ((2**15 + 2**16) >> 17) == 0


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ((np.zeros(3, dtype=np.int16), 16), ValueError),
        ((np.zeros(3, dtype=np.int16), -1), ValueError),
        ((np.zeros(3, dtype=np.int16), True), TypeError),
        ((np.zeros(3, dtype=np.int16), 2.0), TypeError),
        ((np.array([40000]), 3), ValueError),
        ((40000, 3), ValueError),
    ],
)
def test_to_x8_rejects_bad_arguments(args: tuple, error: type) -> None:
    with pytest.raises(error):
        to_x8(*args)
