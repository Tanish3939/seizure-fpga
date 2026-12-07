"""Tests for seizure.golden.fixed against slow, obviously-correct references (N1, R13)."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

from seizure.golden.fixed import (
    bytes_to_words,
    pack_int8_words,
    pack_int16_words,
    rshift_round,
    sat,
    unpack_int8_words,
    unpack_int16_words,
    words_to_bytes,
)

INT64_MAX = 2**63 - 1


def ref_rshift_round(v: int, s: int) -> int:
    """floor(v / 2^s + 1/2) in exact rational arithmetic: round half up."""
    return math.floor(Fraction(v, 2**s) + Fraction(1, 2))


def ref_sat(v: int, bits: int, signed: bool) -> int:
    lo, hi = (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) if signed else (0, 2**bits - 1)
    return min(max(v, lo), hi)


# ---------------------------------------------------------------- rshift_round


def test_rshift_round_spec_examples() -> None:
    assert rshift_round(-3, 1) == -1
    assert rshift_round(3, 1) == 2


@pytest.mark.parametrize(
    ("v", "s", "expected"),
    [
        (-1, 1, 0),  # -0.5 -> 0
        (-2, 1, -1),  # -1.0 -> -1
        (-5, 1, -2),  # -2.5 -> -2
        (5, 1, 3),  # 2.5 -> 3
        (-6, 2, -1),  # -1.5 -> -1
        (-7, 2, -2),  # -1.75 -> -2
        (-8, 2, -2),  # -2.0 -> -2
        (6, 2, 2),  # 1.5 -> 2
        (7, 2, 2),  # 1.75 -> 2
        (-(2**23), 24, 0),  # -0.5 at the filter's Q2.24 shift
        (-(2**23) - 1, 24, -1),
        (-32768, 15, -1),  # int16 minimum by the largest input shift
        (32767, 15, 1),
    ],
)
def test_rshift_round_known_values(v: int, s: int, expected: int) -> None:
    assert rshift_round(v, s) == expected
    assert ref_rshift_round(v, s) == expected
    assert rshift_round(np.array([v], dtype=np.int64), s)[0] == expected


def test_rshift_round_zero_shift_is_identity() -> None:
    assert rshift_round(-7, 0) == -7
    a = np.array([-5, 0, 9], dtype=np.int64)
    out = rshift_round(a, 0)
    np.testing.assert_array_equal(out, a)
    out[0] = 100
    assert a[0] == -5, "s == 0 must return a copy, not the input array"


def test_rshift_round_scalars_match_reference(rng: np.random.Generator) -> None:
    for _ in range(5000):
        s = int(rng.integers(0, 41))
        v = int(rng.integers(-(2**45), 2**45))
        assert rshift_round(v, s) == ref_rshift_round(v, s), (v, s)


def test_rshift_round_big_python_ints_are_exact() -> None:
    assert rshift_round(2**100, 100) == 1
    assert rshift_round(-(2**99), 100) == 0  # -0.5 -> 0
    assert rshift_round(-(2**99) - 1, 100) == -1
    assert rshift_round(3 * 2**80 + 2**79, 80) == 4  # 3.5 -> 4


def test_rshift_round_arrays_match_scalars(rng: np.random.Generator) -> None:
    for s in range(0, 41):
        a = rng.integers(-(2**50), 2**50, size=257, dtype=np.int64)
        out = rshift_round(a, s)
        assert out.dtype == np.int64
        assert out.tolist() == [ref_rshift_round(int(x), s) for x in a]


def test_rshift_round_accepts_narrow_integer_arrays() -> None:
    a = np.array([-32768, -3, 3, 32767], dtype=np.int16)
    out = rshift_round(a, 1)
    assert out.dtype == np.int64
    assert out.tolist() == [-16384, -1, 2, 16384]


def test_rshift_round_numpy_scalar_returns_python_int() -> None:
    out = rshift_round(np.int64(-3), 1)
    assert out == -1
    assert type(out) is int


@pytest.mark.parametrize("s", [-1, -24])
def test_rshift_round_negative_shift_is_illegal(s: int) -> None:
    with pytest.raises(ValueError, match="negative shift"):
        rshift_round(5, s)
    with pytest.raises(ValueError, match="negative shift"):
        rshift_round(np.array([5]), s)


@pytest.mark.parametrize("s", [1.0, True, "1"])
def test_rshift_round_shift_must_be_int(s: object) -> None:
    with pytest.raises(TypeError):
        rshift_round(5, s)  # type: ignore[arg-type]


@pytest.mark.parametrize("v", [1.5, np.float64(2.0), np.array([1.0, 2.0]), True])
def test_rshift_round_refuses_floats_and_bools(v: object) -> None:
    with pytest.raises(TypeError):
        rshift_round(v, 1)


def test_rshift_round_array_limits() -> None:
    with pytest.raises(ValueError, match="too large"):
        rshift_round(np.array([1]), 64)
    with pytest.raises(OverflowError):
        rshift_round(np.array([INT64_MAX]), 1)
    # The largest value that still fits once the rounding term is added.
    largest = INT64_MAX - 1
    assert rshift_round(np.array([largest]), 1)[0] == ref_rshift_round(largest, 1) == 2**62 - 1


# ------------------------------------------------------------------------ sat


@pytest.mark.parametrize("bits", [8, 16, 26, 32, 40])
def test_sat_signed_edges(bits: int) -> None:
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    cases = {lo - 1: lo, lo: lo, lo + 1: lo + 1, -1: -1, 0: 0, hi - 1: hi - 1, hi: hi, hi + 1: hi}
    for v, expected in cases.items():
        assert sat(v, bits, signed=True) == expected
    a = np.array(list(cases), dtype=np.int64)
    np.testing.assert_array_equal(sat(a, bits, signed=True), list(cases.values()))


@pytest.mark.parametrize("bits", [8, 16, 32])
def test_sat_unsigned_edges(bits: int) -> None:
    hi = 2**bits - 1
    cases = {-(2**40): 0, -1: 0, 0: 0, 1: 1, hi - 1: hi - 1, hi: hi, hi + 1: hi}
    for v, expected in cases.items():
        assert sat(v, bits, signed=False) == expected
    a = np.array(list(cases), dtype=np.int64)
    np.testing.assert_array_equal(sat(a, bits, signed=False), list(cases.values()))


def test_sat_spec_values() -> None:
    assert sat(128, 8, True) == 127
    assert sat(-129, 8, True) == -128
    assert sat(256, 8, False) == 255
    assert sat(-1, 8, False) == 0  # requantisation doubles as ReLU (N5)
    assert sat(2**39, 40, True) == 2**39 - 1  # 40-bit filter state (N3)
    assert sat(-(2**39) - 1, 40, True) == -(2**39)
    assert sat(2**31, 32, True) == 2**31 - 1  # score (N6)


def test_sat_random_matches_reference(rng: np.random.Generator) -> None:
    for bits in (2, 5, 8, 16, 32, 40):
        for signed in (True, False):
            a = rng.integers(-(2**42), 2**42, size=500, dtype=np.int64)
            out = sat(a, bits, signed)
            assert out.dtype == np.int64
            assert out.tolist() == [ref_sat(int(x), bits, signed) for x in a]
            assert [sat(int(x), bits, signed) for x in a[:50]] == out[:50].tolist()


def test_sat_full_int64_width() -> None:
    a = np.array([-(2**63), INT64_MAX], dtype=np.int64)
    np.testing.assert_array_equal(sat(a, 64, True), a)
    np.testing.assert_array_equal(sat(a, 64, False), [0, INT64_MAX])


@pytest.mark.parametrize(("bits", "signed"), [(0, True), (-8, True), (8.0, True), (8, 1)])
def test_sat_bad_arguments(bits: object, signed: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        sat(5, bits, signed)  # type: ignore[arg-type]


def test_sat_refuses_floats() -> None:
    with pytest.raises(TypeError):
        sat(1.5, 8, True)
    with pytest.raises(TypeError):
        sat(np.array([1.5]), 8, True)


# -------------------------------------------------------------- word packing


def test_pack_int16_known_words() -> None:
    # H3: first sample in bits 15:0, little-endian words.
    np.testing.assert_array_equal(pack_int16_words([1, -2]), [0xFFFE0001])
    np.testing.assert_array_equal(pack_int16_words([0x1234, 0x5678]), [0x56781234])
    np.testing.assert_array_equal(pack_int16_words([-32768, 32767, 5]), [0x7FFF8000, 0x00000005])
    np.testing.assert_array_equal(pack_int16_words(-1), [0x0000FFFF])


def test_pack_int8_known_words() -> None:
    np.testing.assert_array_equal(pack_int8_words([1, 2, 3, 4, 5]), [0x04030201, 0x00000005])
    np.testing.assert_array_equal(pack_int8_words([-1, 0, 0, -128]), [0x800000FF])
    np.testing.assert_array_equal(pack_int8_words([255, 0, 128, 1], signed=False), [0x018000FF])


def test_blob_magic_bytes() -> None:
    # H4 word 0: magic 0x31505A53 is the bytes "SZP1".
    word = pack_int8_words(list(b"SZP1"), signed=False)
    np.testing.assert_array_equal(word, [0x31505A53])
    assert words_to_bytes(word) == b"SZP1"


def test_pack_returns_uint32_and_unpack_returns_int64() -> None:
    assert pack_int8_words([1]).dtype == np.uint32
    assert pack_int16_words([1]).dtype == np.uint32
    assert unpack_int8_words([1]).dtype == np.int64
    assert unpack_int16_words([1]).dtype == np.int64


@pytest.mark.parametrize(
    ("pack", "values", "signed"),
    [
        (pack_int8_words, [128], True),
        (pack_int8_words, [-129], True),
        (pack_int8_words, [256], False),
        (pack_int8_words, [-1], False),
        (pack_int16_words, [32768], True),
        (pack_int16_words, [-32769], True),
        (pack_int16_words, [65536], False),
        (pack_int16_words, [-1], False),
    ],
)
def test_pack_refuses_out_of_range(pack, values: list[int], signed: bool) -> None:
    with pytest.raises(ValueError, match="range"):
        pack(values, signed=signed)


def test_pack_refuses_2d_and_floats() -> None:
    with pytest.raises(ValueError, match="1-D"):
        pack_int16_words(np.zeros((4, 512), dtype=np.int16))
    with pytest.raises(TypeError):
        pack_int8_words([1.0, 2.0])


@pytest.mark.parametrize("n", range(0, 10))
@pytest.mark.parametrize(
    ("pack", "unpack", "lo", "hi", "per_word", "signed"),
    [
        (pack_int8_words, unpack_int8_words, -128, 127, 4, True),
        (pack_int8_words, unpack_int8_words, 0, 255, 4, False),
        (pack_int16_words, unpack_int16_words, -32768, 32767, 2, True),
        (pack_int16_words, unpack_int16_words, 0, 65535, 2, False),
    ],
)
def test_pack_unpack_round_trip(
    rng: np.random.Generator, n: int, pack, unpack, lo: int, hi: int, per_word: int, signed: bool
) -> None:
    values = rng.integers(lo, hi + 1, size=n, dtype=np.int64)
    words = pack(values, signed=signed)
    assert words.size == -(-n // per_word)
    np.testing.assert_array_equal(unpack(words, n, signed=signed), values)
    padded = unpack(words, signed=signed)
    assert padded.size == words.size * per_word
    assert not padded[n:].any(), "padding must be zero"


def test_round_trip_extremes() -> None:
    for values in ([-128, 127, -1, 0], [-32768, 32767, -1, 0, 1]):
        pack, unpack = (pack_int8_words, unpack_int8_words)
        if min(values) < -128:
            pack, unpack = (pack_int16_words, unpack_int16_words)
        np.testing.assert_array_equal(unpack(pack(values), len(values)), values)


def test_h3_window_layout(rng: np.random.Generator) -> None:
    # H3: time-major, channel-minor; a 4-channel window of 512 samples is 1,024 words.
    x = rng.integers(-32768, 32768, size=(4, 512), dtype=np.int64)
    words = pack_int16_words(x.T.reshape(-1))
    assert words.size == 1024
    assert words[0] == ((int(x[1, 0]) & 0xFFFF) << 16) | (int(x[0, 0]) & 0xFFFF)
    back = unpack_int16_words(words, 4 * 512).reshape(512, 4).T
    np.testing.assert_array_equal(back, x)


def test_debug_layers_word_count() -> None:
    # H2 DEBUG_LAYERS for v1: 2,048 + 1,024 + 1,024 + 32 bytes of uint8 = 1,032 words.
    n_bytes = 2048 + 1024 + 1024 + 32
    assert pack_int8_words(np.zeros(n_bytes, dtype=np.int64), signed=False).size == 1032


@pytest.mark.parametrize(("words", "count"), [([1, 2], 4), ([1, 2], 9), ([1], 0)])
def test_unpack_count_must_match_word_count(words: list[int], count: int) -> None:
    with pytest.raises(ValueError, match="words"):
        unpack_int8_words(words, count)


@pytest.mark.parametrize("words", [[-1], [2**32]])
def test_unpack_refuses_values_that_are_not_words(words: list[int]) -> None:
    with pytest.raises(ValueError, match="2\\^32"):
        unpack_int16_words(words)


def test_words_bytes_round_trip(rng: np.random.Generator) -> None:
    words = rng.integers(0, 2**32, size=33, dtype=np.int64)
    data = words_to_bytes(words)
    assert len(data) == 4 * 33
    out = bytes_to_words(data)
    assert out.dtype == np.uint32
    np.testing.assert_array_equal(out, words)
    assert words_to_bytes([0x04030201]) == b"\x01\x02\x03\x04"  # little-endian


def test_bytes_to_words_needs_whole_words() -> None:
    with pytest.raises(ValueError, match="multiple of 4"):
        bytes_to_words(b"\x00\x01\x02")
    with pytest.raises(ValueError):
        words_to_bytes([2**32])
