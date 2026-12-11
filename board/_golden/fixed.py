"""Rounding, saturation and word-packing helpers shared by every integer model (N1).

These are the only places the project rounds, saturates or packs integers, so the
golden model, the vector writer, the C baseline checks and the board all agree bit
for bit (R8). NumPy-only, because ``make deploy`` copies this package to the board
(R11).

Scalars may be Python or NumPy integers and come back as Python ints. Arrays come
back as int64 (rounding, saturation, unpacking) or uint32 (packed words). Floats and
booleans are refused with ``TypeError`` so a stray float can never enter the
integer path.

Word layout (H2, H3, H4): 32-bit words are little-endian. Packed values fill a word
from the least significant end: the first int16 sits in bits 15:0, the first 8-bit
value in bits 7:0. A short final word is zero-padded.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = [
    "bytes_to_words",
    "pack_int8_words",
    "pack_int16_words",
    "rshift_round",
    "sat",
    "unpack_int8_words",
    "unpack_int16_words",
    "words_to_bytes",
]

_INT64_MIN = int(np.iinfo(np.int64).min)
_INT64_MAX = int(np.iinfo(np.int64).max)
_WORD_MAX = 0xFFFF_FFFF
# Largest shift for int64 arrays: the rounding term 1 << (s - 1) must fit int64.
_ARRAY_SHIFT_MAX = 63


def _is_int_scalar(v: Any) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))


def _int64_array(v: Any, name: str) -> np.ndarray:
    a = np.asarray(v)
    if a.dtype.kind not in "iu":
        raise TypeError(f"{name} must hold integers, got dtype {a.dtype}")
    if a.dtype == np.uint64 and a.size and int(a.max()) > _INT64_MAX:
        raise OverflowError(f"{name} has values above the int64 range")
    return a.astype(np.int64, copy=False)


def _check_shift(s: Any) -> int:
    if not _is_int_scalar(s):
        raise TypeError(f"shift must be an integer, got {type(s).__name__}")
    s = int(s)
    if s < 0:
        raise ValueError(f"negative shift {s} is illegal (N1)")
    return s


def rshift_round(v: Any, s: int) -> Any:
    """Arithmetic right shift by ``s`` that rounds half up (N1).

    Returns ``(v + (1 << (s - 1))) >> s`` for ``s > 0`` and ``v`` for ``s == 0``. On
    negative values this rounds ties towards plus infinity: ``rshift_round(-3, 1) == -1``
    and ``rshift_round(3, 1) == 2``.
    """
    s = _check_shift(s)
    if _is_int_scalar(v):
        v = int(v)
        return v if s == 0 else (v + (1 << (s - 1))) >> s
    a = _int64_array(v, "rshift_round input")
    if s == 0:
        return a.copy()
    if s > _ARRAY_SHIFT_MAX:
        raise ValueError(f"shift {s} is too large for int64 arrays (max {_ARRAY_SHIFT_MAX})")
    half = 1 << (s - 1)
    if a.size and int(a.max()) > _INT64_MAX - half:
        raise OverflowError("rshift_round would overflow int64; values are too large")
    return (a + np.int64(half)) >> np.int64(s)


def _sat_bounds(bits: Any, signed: Any) -> tuple[int, int]:
    if not _is_int_scalar(bits) or int(bits) < 1:
        raise ValueError(f"bits must be a positive integer, got {bits!r}")
    if not isinstance(signed, (bool, np.bool_)):
        raise TypeError("signed must be True or False")
    bits = int(bits)
    if signed:
        return -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    return 0, (1 << bits) - 1


def sat(v: Any, bits: int, signed: bool) -> Any:
    """Clamp to ``bits`` bits (N1).

    The range is ``[-2^(bits-1), 2^(bits-1) - 1]`` if signed, else ``[0, 2^bits - 1]``.
    """
    lo, hi = _sat_bounds(bits, signed)
    if _is_int_scalar(v):
        v = int(v)
        return lo if v < lo else hi if v > hi else v
    a = _int64_array(v, "sat input")
    return np.clip(a, max(lo, _INT64_MIN), min(hi, _INT64_MAX))


def _pack(values: Any, width: int, signed: bool, name: str) -> np.ndarray:
    a = _int64_array(values, name)
    if a.ndim > 1:
        raise ValueError(f"{name} takes a scalar or a 1-D array; flatten in the layout you mean")
    a = a.reshape(-1)
    lo, hi = _sat_bounds(width, signed)
    if a.size and (int(a.min()) < lo or int(a.max()) > hi):
        kind = "signed" if signed else "unsigned"
        raise ValueError(f"{name}: values outside the {kind} {width}-bit range [{lo}, {hi}]")
    per_word = 32 // width
    lanes = (a & ((1 << width) - 1)).astype(np.uint64)
    lanes = np.concatenate([lanes, np.zeros((-lanes.size) % per_word, dtype=np.uint64)])
    lanes = lanes.reshape(-1, per_word)
    words = np.zeros(lanes.shape[0], dtype=np.uint64)
    for i in range(per_word):
        words |= lanes[:, i] << np.uint64(i * width)
    return words.astype(np.uint32)


def _unpack(words: Any, count: int | None, width: int, signed: bool, name: str) -> np.ndarray:
    w = _int64_array(words, name).reshape(-1)
    if w.size and (int(w.min()) < 0 or int(w.max()) > _WORD_MAX):
        raise ValueError(f"{name}: words must lie in [0, 2^32 - 1]")
    per_word = 32 // width
    total = w.size * per_word
    if count is None:
        count = total
    if not _is_int_scalar(count) or int(count) < 0:
        raise ValueError(f"{name}: count must be a non-negative integer")
    count = int(count)
    if -(-count // per_word) != w.size:
        raise ValueError(f"{name}: {count} values need {-(-count // per_word)} words, got {w.size}")
    mask = (1 << width) - 1
    lanes = np.stack([(w >> (i * width)) & mask for i in range(per_word)], axis=1)
    values = lanes.reshape(-1)[:count]
    if signed:
        values = np.where(values >= (1 << (width - 1)), values - (1 << width), values)
    return values.astype(np.int64)


def pack_int8_words(values: Any, signed: bool = True) -> np.ndarray:
    """Pack 8-bit values four per uint32 word, first value in bits 7:0.

    ``signed=True`` takes int8 values in [-128, 127]; ``signed=False`` takes uint8
    values in [0, 255], such as activations after ReLU (H2).
    """
    return _pack(values, 8, signed, "pack_int8_words")


def unpack_int8_words(words: Any, count: int | None = None, signed: bool = True) -> np.ndarray:
    """Inverse of :func:`pack_int8_words`; ``count`` drops the zero padding of the last word."""
    return _unpack(words, count, 8, signed, "unpack_int8_words")


def pack_int16_words(values: Any, signed: bool = True) -> np.ndarray:
    """Pack 16-bit values two per uint32 word, first value in bits 15:0 (H3)."""
    return _pack(values, 16, signed, "pack_int16_words")


def unpack_int16_words(words: Any, count: int | None = None, signed: bool = True) -> np.ndarray:
    """Inverse of :func:`pack_int16_words`; ``count`` drops the zero padding of the last word."""
    return _unpack(words, count, 16, signed, "unpack_int16_words")


def words_to_bytes(words: Any) -> bytes:
    """Serialise 32-bit words little-endian, as the DMA and the blob format see them."""
    w = _int64_array(words, "words_to_bytes").reshape(-1)
    if w.size and (int(w.min()) < 0 or int(w.max()) > _WORD_MAX):
        raise ValueError("words_to_bytes: words must lie in [0, 2^32 - 1]")
    return w.astype("<u4").tobytes()


def bytes_to_words(data: bytes) -> np.ndarray:
    """Read little-endian 32-bit words; the length must be a multiple of 4."""
    if len(data) % 4:
        raise ValueError(f"bytes_to_words: length {len(data)} is not a multiple of 4")
    return np.frombuffer(data, dtype="<u4").astype(np.uint32)
