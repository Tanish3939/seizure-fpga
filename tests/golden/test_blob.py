"""Tests for seizure.golden.blob: the profile blob of H4 and the loader's checks (H6)."""

from __future__ import annotations

import zlib
from dataclasses import replace

import numpy as np
import pytest

from seizure.golden.blob import (
    ERR_ARCH,
    ERR_CHANNELS,
    ERR_CRC,
    ERR_LENGTH,
    ERR_MAGIC,
    ERR_VERSION,
    HEADER_WORDS,
    MAGIC,
    BlobError,
    ProfileError,
    blob_words,
    expected_shapes,
    pack,
    unpack,
    validate,
)
from seizure.golden.fixed import bytes_to_words, pack_int8_words, words_to_bytes


def _rewrite(blob: bytes, index: int, value: int, *, fix_crc: bool) -> bytes:
    """``blob`` with word ``index`` replaced; the CRC recomputed if asked."""
    words = bytes_to_words(blob).astype(np.int64)
    words[index] = value
    data = words_to_bytes(words)
    if fix_crc:
        data = data[:-4] + words_to_bytes([zlib.crc32(data[:-4])])
    return data


@pytest.mark.parametrize(("arch_id", "n_channels"), [(0, 2), (1, 4), (1, 8), (2, 6)])
def test_unpack_inverts_pack(make_profile, arch_id: int, n_channels: int) -> None:
    rng = np.random.default_rng(arch_id * 10 + n_channels)
    p = make_profile(rng, arch_id, n_channels, alert=-12345, profile_id=23_004)
    blob = pack(p)
    assert len(blob) == 4 * blob_words(arch_id, n_channels)
    assert unpack(blob) == p
    assert unpack(blob, arch_id=arch_id, n_channels=n_channels) == p


def test_blob_sizes_of_h4() -> None:
    # H4: v1 with 4 channels is 2,155 words (8,620 bytes).
    assert blob_words(1, 4) == 2155
    assert blob_words(1, 8) == 2267


def test_header_and_layout(make_profile, filter_coeffs) -> None:
    p = make_profile(np.random.default_rng(1), 1, 4, shifts=(7, 8, 31), alert=-2, input_shift=15)
    blob = pack(p)
    assert len(blob) == 8620
    w = bytes_to_words(blob).astype(np.int64)
    assert w[0] == MAGIC and blob[:4] == b"SZP1"
    assert list(w[1:9]) == [1, 2155, 1001, 4, 1, 15, 7 | 8 << 8 | 31 << 16, (1 << 32) - 2]
    coeffs = np.where(w[9:24] >= 1 << 31, w[9:24] - (1 << 32), w[9:24]).reshape(3, 5)
    assert np.array_equal(coeffs, filter_coeffs)
    # conv1 weights [out][in][k], four per word, then the conv1 biases as int32.
    n_w1 = 16 * 4 * 7
    first = HEADER_WORDS + 15
    assert np.array_equal(w[first : first + n_w1 // 4], pack_int8_words(p.weights[0].reshape(-1)))
    biases = w[first + n_w1 // 4 : first + n_w1 // 4 + 16]
    assert np.array_equal(np.where(biases >= 1 << 31, biases - (1 << 32), biases), p.biases[0])
    assert w[-1] == zlib.crc32(blob[:-4])


def test_weights_are_zero_padded_to_a_word(make_profile) -> None:
    # conv1 of v2 with 2 channels holds 16 x 2 x 31 = 992 weights: a whole number of
    # words; 6 channels of v0 give 16 x 6 x 7 = 672. Both must round-trip, as must an
    # odd count, which only the shapes of H4 rule out.
    for arch_id, n_ch in ((2, 2), (0, 6)):
        p = make_profile(np.random.default_rng(n_ch), arch_id, n_ch)
        assert unpack(pack(p)) == p


@pytest.mark.parametrize("where", ["profile_id", "filter", "weight", "bias", "fc", "crc"])
def test_a_corrupted_byte_is_error_6(make_profile, where: str) -> None:
    p = make_profile(np.random.default_rng(2), 1, 4)
    blob = bytearray(pack(p))
    offset = {
        "profile_id": 4 * 3,
        "filter": 4 * 12 + 1,
        "weight": 4 * 30 + 2,
        "bias": 4 * (HEADER_WORDS + 15 + 112) + 3,
        "fc": len(blob) - 4 * 3,
        "crc": len(blob) - 1,
    }[where]
    blob[offset] ^= 0x10
    with pytest.raises(BlobError) as excinfo:
        unpack(bytes(blob))
    assert excinfo.value.code == ERR_CRC
    assert "error 6" in str(excinfo.value)


def test_error_codes_1_to_5(make_profile) -> None:
    p = make_profile(np.random.default_rng(3), 1, 4)
    blob = pack(p)

    def code(data: bytes, **kwargs) -> int:
        with pytest.raises(BlobError) as excinfo:
            unpack(data, **kwargs)
        return excinfo.value.code

    assert code(_rewrite(blob, 0, MAGIC ^ 1, fix_crc=True)) == ERR_MAGIC
    assert code(b"\x00\x00") == ERR_LENGTH
    assert code(_rewrite(blob, 1, 2, fix_crc=True)) == ERR_VERSION
    assert code(blob[:-4]) == ERR_LENGTH  # one word short
    assert code(blob + b"\x00\x00\x00\x00") == ERR_LENGTH  # one word long
    assert code(_rewrite(blob, 2, 2154, fix_crc=True)) == ERR_LENGTH  # total_words wrong
    assert code(blob[: 4 * 10]) == ERR_LENGTH  # ends inside the header
    assert code(blob, arch_id=0) == ERR_ARCH  # the IP was compiled for v0
    assert code(_rewrite(blob, 5, 7, fix_crc=True)) == ERR_ARCH  # unknown arch_id
    assert code(blob, n_channels=8) == ERR_CHANNELS
    assert code(_rewrite(blob, 4, 3, fix_crc=True)) == ERR_CHANNELS  # 3 channels: not allowed
    # A count the accelerator takes but that does not match the blob's length.
    assert code(_rewrite(blob, 4, 8, fix_crc=True)) == ERR_LENGTH


def test_the_magic_is_checked_before_the_version(make_profile) -> None:
    blob = pack(make_profile(np.random.default_rng(4), 1, 4))
    bad = _rewrite(_rewrite(blob, 1, 9, fix_crc=False), 0, 0, fix_crc=False)
    with pytest.raises(BlobError) as excinfo:
        unpack(bad)
    assert excinfo.value.code == ERR_MAGIC


def test_shift_word_bits_above_23_are_refused(make_profile) -> None:
    blob = pack(make_profile(np.random.default_rng(5), 1, 4))
    word = bytes_to_words(blob)[7]
    with pytest.raises(ProfileError, match="above bit 23"):
        unpack(_rewrite(blob, 7, int(word) | 1 << 24, fix_crc=True))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"input_shift": 16}, "input_shift"),
        ({"input_shift": -1}, "input_shift"),
        ({"shifts": (7, 8, 32)}, "shifts"),
        ({"shifts": (7, 8)}, "shifts"),
        ({"default_alert_thresh": 1 << 31}, "default_alert_thresh"),
        ({"profile_id": 1 << 32}, "profile_id"),
        ({"n_channels": 3}, "n_channels"),
        ({"arch_id": 3}, "arch_id"),
    ],
)
def test_validate_rejects_fields_out_of_range(make_profile, change, message) -> None:
    p = replace(make_profile(np.random.default_rng(6), 1, 4), **change)
    with pytest.raises(ProfileError, match=message):
        validate(p)
    with pytest.raises(ProfileError):
        pack(p)


def test_validate_rejects_bad_arrays(make_profile) -> None:
    p = make_profile(np.random.default_rng(7), 1, 4)
    w = [np.array(x) for x in p.weights]
    b = [np.array(x) for x in p.biases]
    w0 = w[0].copy()
    w0[0, 0, 0] = -128  # int8, but outside the narrow range of N5
    with pytest.raises(ProfileError, match="127"):
        validate(replace(p, weights=(w0, *w[1:])))
    with pytest.raises(ProfileError, match="shape"):
        validate(replace(p, weights=(w[0][:, :, :6], *w[1:])))
    b1 = b[1].copy()
    b1[0] = 1 << 31
    with pytest.raises(ProfileError, match="int32"):
        validate(replace(p, biases=(b[0], b1, *b[2:])))
    with pytest.raises(ProfileError, match="shape"):
        validate(replace(p, biases=(b[0][:15], *b[1:])))
    coeffs = np.array(p.filter_coeffs)
    coeffs[0, 0] = 1 << 25  # outside 26-bit signed
    with pytest.raises(ProfileError, match="26-bit"):
        validate(replace(p, filter_coeffs=coeffs))
    with pytest.raises(ProfileError, match=r"\(3, 5\)"):
        validate(replace(p, filter_coeffs=coeffs[:2]))


def test_profiles_are_frozen_values(make_profile) -> None:
    p = make_profile(np.random.default_rng(8), 1, 4)
    q = make_profile(np.random.default_rng(8), 1, 4)
    assert p == q and p is not q
    assert p != replace(p, default_alert_thresh=1)
    with pytest.raises(ValueError, match="read-only"):
        p.weights[0][0, 0, 0] = 1
    with pytest.raises(TypeError):
        hash(p)


def test_expected_shapes_follow_the_variant() -> None:
    weights, biases = expected_shapes(2, 6)
    assert weights == [(16, 6, 31), (32, 16, 5), (32, 32, 3), (2, 32)]
    assert biases == [(16,), (32,), (32,), (2,)]
