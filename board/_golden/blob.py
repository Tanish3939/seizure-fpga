"""Patient profiles and the profile blob v1: pack, unpack and validate (H4, H6).

A :class:`Profile` holds what the accelerator needs for one patient model: its id, the
channel count, the variant (``arch_id``), the input shift (N4), the three layer shifts
(N5), a suggested alert threshold, the Q2.24 filter coefficients (N3) and the integer
weights and biases. :func:`pack` writes the little-endian H4 words. :func:`unpack` checks
a blob in the order the HLS loader does (magic, version, length, arch_id, n_channels,
CRC) and raises :class:`BlobError` carrying the H6 code of the first check that fails.

Blob layout (H4), 32-bit words:

- 0 magic ``0x31505A53``; 1 version 1; 2 total words, header and CRC included;
  3 profile_id; 4 n_channels; 5 arch_id; 6 input_shift; 7 ``s1 | s2 << 8 | s3 << 16``;
  8 default_alert_thresh (int32).
- 9–23 the filter: 3 sections × (b0, b1, b2, a1, a2), int32 Q2.24.
- conv1 weights int8 ``[out][in][k]`` packed 4 per word (first value in bits 7:0) and
  zero-padded to a word, then conv1 biases as int32; conv2; conv3; FC weights int8
  ``[2][32]``, then the 2 FC biases.
- Last word: ``zlib.crc32`` of every preceding byte.

:func:`unpack` also runs :func:`validate`, so a blob whose CRC is right but whose fields
break N3–N5 (a shift above 31, a weight of -128) raises :class:`ProfileError`. The HLS
loader does not check those fields; they can only come from a broken packer.

NumPy-only (R11): ``make deploy`` copies this module to the board.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from .arch import ALLOWED_N_CHANNELS, HEAD_CHANNELS, N_CLASSES, arch_layers
from .fixed import bytes_to_words, pack_int8_words, unpack_int8_words, words_to_bytes

__all__ = [
    "ERR_ARCH",
    "ERR_CHANNELS",
    "ERR_CRC",
    "ERR_LENGTH",
    "ERR_MAGIC",
    "ERR_VERSION",
    "MAGIC",
    "VERSION",
    "BlobError",
    "Profile",
    "ProfileError",
    "blob_words",
    "expected_shapes",
    "pack",
    "unpack",
    "validate",
]

MAGIC = 0x31505A53  # the bytes "SZP1"
VERSION = 1
HEADER_WORDS = 9
FILTER_SECTIONS = 3
FILTER_TERMS = 5  # b0, b1, b2, a1, a2
FILTER_WORDS = FILTER_SECTIONS * FILTER_TERMS
COEF_BITS = 26  # Q2.24 (N3)
WEIGHT_MAX = 127  # int8 weights lie in [-127, 127] (N5)
MAX_INPUT_SHIFT = 15  # N4
MAX_LAYER_SHIFT = 31  # N5
N_LAYERS = 3

# H6 error codes the loader can raise; 7-9 belong to the accelerator's other paths.
ERR_MAGIC = 1
ERR_VERSION = 2
ERR_LENGTH = 3
ERR_ARCH = 4
ERR_CHANNELS = 5
ERR_CRC = 6

_INT32 = (-(1 << 31), (1 << 31) - 1)
_UINT32_MAX = (1 << 32) - 1


class BlobError(ValueError):
    """A blob failed one of the loader's checks; ``code`` is its H6 error code."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(f"error {code}: {message}")
        self.code = code


class ProfileError(ValueError):
    """A profile field breaks the numeric contract (N3-N5) or the blob layout (H4)."""


def _frozen(a: Any) -> np.ndarray:
    out = np.array(a, dtype=np.int64, copy=True)
    out.setflags(write=False)
    return out


@dataclass(frozen=True, eq=False)
class Profile:
    """One patient model as the accelerator stores it (H4).

    ``weights`` are int64 arrays holding int8 values: conv1 ``[16][n_channels][k1]``,
    conv2, conv3 (``[out][in][k]``) and the FC layer ``[2][32]``. ``biases`` hold int32
    values, one per output. ``filter_coeffs`` is ``[3][5]``: (b0, b1, b2, a1, a2) per
    section in Q2.24. Arrays are copied and made read-only.
    """

    profile_id: int
    n_channels: int
    arch_id: int
    input_shift: int
    shifts: tuple[int, int, int]
    default_alert_thresh: int
    filter_coeffs: np.ndarray
    weights: tuple[np.ndarray, ...]
    biases: tuple[np.ndarray, ...]

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        for name in ("profile_id", "n_channels", "arch_id", "input_shift", "default_alert_thresh"):
            set_(self, name, _as_int(getattr(self, name), name))
        set_(self, "shifts", tuple(_as_int(s, "shift") for s in self.shifts))
        set_(self, "filter_coeffs", _frozen(self.filter_coeffs))
        set_(self, "weights", tuple(_frozen(w) for w in self.weights))
        set_(self, "biases", tuple(_frozen(b) for b in self.biases))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Profile):
            return NotImplemented
        scalars = ("profile_id", "n_channels", "arch_id", "input_shift", "shifts")
        if any(getattr(self, n) != getattr(other, n) for n in scalars):
            return False
        if self.default_alert_thresh != other.default_alert_thresh:
            return False
        if not np.array_equal(self.filter_coeffs, other.filter_coeffs):
            return False
        if len(self.weights) != len(other.weights) or len(self.biases) != len(other.biases):
            return False
        pairs = [*zip(self.weights, other.weights, strict=True)]
        pairs += zip(self.biases, other.biases, strict=True)
        return all(a.shape == b.shape and np.array_equal(a, b) for a, b in pairs)

    __hash__ = None  # type: ignore[assignment]


def _as_int(v: Any, name: str) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
        raise ProfileError(f"{name} must be an integer, got {type(v).__name__}")
    return int(v)


def expected_shapes(
    arch_id: int, n_channels: int
) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    """Weight and bias shapes of a profile with this variant and channel count."""
    shapes, bias_shapes = [], []
    in_ch = n_channels
    for layer in arch_layers(arch_id):
        shapes.append((layer.out, in_ch, layer.k))
        bias_shapes.append((layer.out,))
        in_ch = layer.out
    if in_ch != HEAD_CHANNELS:
        raise ProfileError(f"arch_id {arch_id} ends with {in_ch} channels, not {HEAD_CHANNELS}")
    shapes.append((N_CLASSES, HEAD_CHANNELS))
    bias_shapes.append((N_CLASSES,))
    return shapes, bias_shapes


def _words(n_values: int, per_word: int) -> int:
    return -(-n_values // per_word)


def blob_words(arch_id: int, n_channels: int) -> int:
    """Length in words of the blob of a profile with this variant and channel count.

    2,155 for v1 with 4 channels (H4).
    """
    shapes, bias_shapes = expected_shapes(arch_id, n_channels)
    body = sum(_words(int(np.prod(s)), 4) + b[0] for s, b in zip(shapes, bias_shapes, strict=True))
    return HEADER_WORDS + FILTER_WORDS + body + 1


def validate(profile: Profile) -> None:
    """Raise :class:`ProfileError` unless every field fits the contract (N3-N5, H4)."""
    p = profile
    if not 0 <= p.profile_id <= _UINT32_MAX:
        raise ProfileError(f"profile_id {p.profile_id} does not fit uint32")
    if p.n_channels not in ALLOWED_N_CHANNELS:
        raise ProfileError(f"n_channels must be one of {ALLOWED_N_CHANNELS}, got {p.n_channels}")
    try:
        shapes, bias_shapes = expected_shapes(p.arch_id, p.n_channels)
    except ValueError as exc:
        raise ProfileError(str(exc)) from exc
    if not 0 <= p.input_shift <= MAX_INPUT_SHIFT:
        raise ProfileError(f"input_shift must lie in [0, {MAX_INPUT_SHIFT}], got {p.input_shift}")
    if len(p.shifts) != N_LAYERS or not all(0 <= s <= MAX_LAYER_SHIFT for s in p.shifts):
        raise ProfileError(f"shifts must be 3 values in [0, {MAX_LAYER_SHIFT}], got {p.shifts}")
    if not _INT32[0] <= p.default_alert_thresh <= _INT32[1]:
        raise ProfileError(f"default_alert_thresh {p.default_alert_thresh} does not fit int32")
    c = p.filter_coeffs
    if c.shape != (FILTER_SECTIONS, FILTER_TERMS):
        raise ProfileError(f"filter_coeffs must have shape (3, 5), got {c.shape}")
    lo, hi = -(1 << (COEF_BITS - 1)), (1 << (COEF_BITS - 1)) - 1
    if int(c.min()) < lo or int(c.max()) > hi:
        raise ProfileError(f"a filter coefficient does not fit {COEF_BITS}-bit signed (N3)")
    if len(p.weights) != len(shapes) or len(p.biases) != len(bias_shapes):
        raise ProfileError(
            f"expected {len(shapes)} weight and bias arrays, got {len(p.weights)} and "
            f"{len(p.biases)}"
        )
    for i, (w, b, ws, bs) in enumerate(zip(p.weights, p.biases, shapes, bias_shapes, strict=True)):
        name = f"layer {i + 1}" if i < N_LAYERS else "fc"
        if w.shape != ws:
            raise ProfileError(f"{name} weights have shape {w.shape}, expected {ws}")
        if b.shape != bs:
            raise ProfileError(f"{name} biases have shape {b.shape}, expected {bs}")
        if w.size and (int(w.min()) < -WEIGHT_MAX or int(w.max()) > WEIGHT_MAX):
            raise ProfileError(f"{name} weights leave [-{WEIGHT_MAX}, {WEIGHT_MAX}] (N5)")
        if b.size and (int(b.min()) < _INT32[0] or int(b.max()) > _INT32[1]):
            raise ProfileError(f"{name} biases do not fit int32")


def _u32(values: Any) -> np.ndarray:
    """int32 values as their two's-complement uint32 words."""
    return (np.asarray(values, dtype=np.int64).reshape(-1) & _UINT32_MAX).astype(np.uint32)


def _s32(words: np.ndarray) -> np.ndarray:
    w = words.astype(np.int64)
    return np.where(w >= 1 << 31, w - (1 << 32), w)


def pack(profile: Profile) -> bytes:
    """The H4 blob of ``profile``; :func:`validate` runs first."""
    validate(profile)
    p = profile
    total = blob_words(p.arch_id, p.n_channels)
    s1, s2, s3 = p.shifts
    header = [
        MAGIC,
        VERSION,
        total,
        p.profile_id,
        p.n_channels,
        p.arch_id,
        p.input_shift,
        s1 | s2 << 8 | s3 << 16,
        p.default_alert_thresh & _UINT32_MAX,
    ]
    parts = [np.asarray(header, dtype=np.uint32), _u32(p.filter_coeffs)]
    for w, b in zip(p.weights, p.biases, strict=True):
        parts.append(pack_int8_words(w.reshape(-1)))
        parts.append(_u32(b))
    body = np.concatenate(parts)
    if body.size + 1 != total:
        raise AssertionError(f"packed {body.size + 1} words, expected {total}")
    data = words_to_bytes(body)
    return data + words_to_bytes([zlib.crc32(data)])


def unpack(data: bytes, *, arch_id: int | None = None, n_channels: int | None = None) -> Profile:
    """Parse and check a blob as the loader does, then :func:`validate` it.

    Raises :class:`BlobError` with the H6 code of the first failed check: 1 bad magic,
    2 bad version, 3 bad length, 4 arch mismatch (an unknown ``arch_id``, or one other
    than ``arch_id`` when given, as the compiled IP would see it), 5 channel mismatch
    (a count the accelerator does not take, or other than ``n_channels`` when given),
    6 CRC failure.
    """
    data = bytes(data)
    n = len(data) // 4
    words = bytes_to_words(data[: 4 * n])
    if n < 1:
        raise BlobError(ERR_LENGTH, f"{len(data)} bytes is too short for a blob")
    if int(words[0]) != MAGIC:
        raise BlobError(ERR_MAGIC, f"magic is 0x{int(words[0]):08X}, expected 0x{MAGIC:08X}")
    if n < 2:
        raise BlobError(ERR_LENGTH, "the blob ends before its version word")
    if int(words[1]) != VERSION:
        raise BlobError(ERR_VERSION, f"version is {int(words[1])}, expected {VERSION}")
    if n < HEADER_WORDS + FILTER_WORDS + 1:
        raise BlobError(ERR_LENGTH, f"{len(data)} bytes is too short for a blob")
    total = int(words[2])
    if len(data) != 4 * total:
        raise BlobError(ERR_LENGTH, f"total_words is {total}; the blob has {len(data)} bytes")
    blob_arch, blob_ch = int(words[5]), int(words[4])
    try:
        arch_layers(blob_arch)
    except ValueError as exc:
        raise BlobError(ERR_ARCH, str(exc)) from exc
    if arch_id is not None and blob_arch != arch_id:
        raise BlobError(ERR_ARCH, f"arch_id is {blob_arch}, expected {arch_id}")
    if blob_ch not in ALLOWED_N_CHANNELS:
        raise BlobError(ERR_CHANNELS, f"n_channels is {blob_ch}, allowed {ALLOWED_N_CHANNELS}")
    if n_channels is not None and blob_ch != n_channels:
        raise BlobError(ERR_CHANNELS, f"n_channels is {blob_ch}, expected {n_channels}")
    expected = blob_words(blob_arch, blob_ch)
    if total != expected:
        raise BlobError(
            ERR_LENGTH,
            f"total_words is {total}; arch_id {blob_arch} with {blob_ch} channels needs {expected}",
        )
    crc = zlib.crc32(data[:-4])
    if crc != int(words[-1]):
        raise BlobError(ERR_CRC, f"CRC is 0x{int(words[-1]):08X}, computed 0x{crc:08X}")
    profile = _parse(words, blob_arch, blob_ch)
    validate(profile)
    return profile


def _parse(words: np.ndarray, arch_id: int, n_channels: int) -> Profile:
    shifts_word = int(words[7])
    shapes, bias_shapes = expected_shapes(arch_id, n_channels)
    pos = HEADER_WORDS
    coeffs = _s32(words[pos : pos + FILTER_WORDS]).reshape(FILTER_SECTIONS, FILTER_TERMS)
    pos += FILTER_WORDS
    weights, biases = [], []
    for shape, bias_shape in zip(shapes, bias_shapes, strict=True):
        count = int(np.prod(shape))
        n_words = _words(count, 4)
        weights.append(unpack_int8_words(words[pos : pos + n_words], count).reshape(shape))
        pos += n_words
        biases.append(_s32(words[pos : pos + bias_shape[0]]))
        pos += bias_shape[0]
    if shifts_word >> 24:
        raise ProfileError(f"layer shift word 0x{shifts_word:08X} has bits set above bit 23")
    return Profile(
        profile_id=int(words[3]),
        n_channels=n_channels,
        arch_id=arch_id,
        input_shift=int(words[6]),
        shifts=(shifts_word & 0xFF, (shifts_word >> 8) & 0xFF, (shifts_word >> 16) & 0xFF),
        default_alert_thresh=int(_s32(words[8:9])[0]),
        filter_coeffs=coeffs,
        weights=tuple(weights),
        biases=tuple(biases),
    )
