"""Golden test vectors: the accelerator's exact outputs, call by call (SPEC.md, Task 5.7).

:func:`run_windows` models the IP over a sequence of single-window calls (H1-H3): each
window's ``flags`` may zero the filter state first (``RESET_FILTER``) or skip the filter
(``BYPASS_FILTER``, the input is already ``y16``); otherwise the state carries over from
the previous window, so consecutive windows filter as one signal (H2). A bypassed window
leaves the filter state as it was (decision D58). Then N4 gives ``x8`` and the integer
CNN (:mod:`.cnn_int`) the layer outputs and the score.

One vector set is a directory of little-endian files (``FILES``):

- ``profile.bin``: the profile blob (H4).
- ``input.bin``: the H3 stream of every window back to back: per window, for t, for c,
  one int16, two per word, the first in bits 15:0.
- ``flags.bin``: one uint32 of flags per window.
- ``expected_y16.bin``: the ``FILTER_ONLY`` output of every window, packed as the input.
- ``expected_x8.bin``: the ``x8`` words of ``DEBUG_TAP`` (time-major, channel-minor,
  int8 four per word, the first in bits 7:0).
- ``expected_layers.bin``: the data words of ``DEBUG_LAYERS``: conv1 after its pool,
  conv2 after its pool, conv3 and ``g``, each channel-major ``[c][t]`` (D51), uint8 four
  per word, each tensor starting on a new word.
- ``expected_score.bin``: one int32 score per window.
- ``meta.json``: counts, channel count, arch_id, flags, the layout, the set's source and
  every file's size and SHA-256.

The expected files hold the data words only: the ``score`` word that ``DEBUG_TAP`` and
``DEBUG_LAYERS`` append is the window's entry of ``expected_score.bin`` (D58).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .blob import Profile, pack, unpack
from .cnn_int import infer_batch
from .filter_fixed import N3_FORMAT, FilterFormat, filter_fast, reset_state, to_x8, to_y16
from .fixed import (
    bytes_to_words,
    pack_int8_words,
    pack_int16_words,
    unpack_int8_words,
    unpack_int16_words,
    words_to_bytes,
)

__all__ = [
    "FILES",
    "FLAG_BYPASS_FILTER",
    "FLAG_RESET_FILTER",
    "FORMAT_VERSION",
    "LAYER_KEYS",
    "Expected",
    "VectorSet",
    "VectorSetError",
    "check_set",
    "digest",
    "layer_words",
    "pack_samples",
    "pack_x8",
    "read_set",
    "run_windows",
    "set_files",
    "write_set",
]

#: H1 ``flags``: bit0 zeroes the filter state first; bit1 skips the filter.
FLAG_RESET_FILTER = 1
FLAG_BYPASS_FILTER = 2
_KNOWN_FLAGS = FLAG_RESET_FILTER | FLAG_BYPASS_FILTER
#: The tensors of DEBUG_LAYERS, in stream order (H2).
LAYER_KEYS = ("conv1", "conv2", "conv3", "g")
FILES = (
    "profile.bin",
    "input.bin",
    "flags.bin",
    "expected_y16.bin",
    "expected_x8.bin",
    "expected_layers.bin",
    "expected_score.bin",
)
META = "meta.json"
#: Version of this directory format, recorded in meta.json.
FORMAT_VERSION = 1


class VectorSetError(ValueError):
    """A vector set is malformed, or a file does not match its recorded SHA-256."""


@dataclass(frozen=True, eq=False)
class Expected:
    """Expected outputs of a run of windows, stacked along the first axis."""

    y16: np.ndarray  # int16 (n, n_channels, samples)
    x8: np.ndarray  # int8 (n, n_channels, samples)
    layers: dict[str, np.ndarray]  # LAYER_KEYS -> uint8 values as int64, (n, c, t) or (n, c)
    score: np.ndarray  # int64 (n,)


def _check_windows(profile: Profile, samples: Any, flags: Any) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(samples)
    if x.ndim != 3:
        raise ValueError(f"samples must have shape (windows, n_channels, samples), got {x.shape}")
    if x.dtype != np.int16:
        raise TypeError(f"samples must be int16, got {x.dtype}")
    if x.shape[1] != profile.n_channels:
        raise ValueError(f"samples have {x.shape[1]} channels, the profile {profile.n_channels}")
    f = np.asarray(flags)
    if f.shape != (x.shape[0],) or f.dtype.kind not in "iu":
        raise ValueError(f"flags must be one integer per window, got {f.dtype} {f.shape}")
    if f.size and (int(f.min()) < 0 or int(f.max()) & ~_KNOWN_FLAGS):
        raise ValueError(f"flags may only set bits {_KNOWN_FLAGS:#x}")
    return x, f.astype(np.int64)


def run_windows(
    profile: Profile,
    samples: Any,
    flags: Any,
    *,
    state: np.ndarray | None = None,
    fmt: FilterFormat = N3_FORMAT,
    backend: str | None = None,
) -> tuple[Expected, np.ndarray]:
    """Expected outputs of one call per window; ``samples`` int16 ``(windows, n_channels,
    samples)``, raw or (for bypassed windows) already filtered.

    ``state`` is the filter state before the first window (``None``: zero, as after a
    reset). ``backend`` is :func:`filter_fast`'s; the board asks for ``"numpy"`` (R11).
    Returns the outputs and the filter state after the last window.
    """
    x, f = _check_windows(profile, samples, flags)
    n_windows, n_ch, _ = x.shape
    st = reset_state(n_ch) if state is None else np.array(state, dtype=np.int64)
    y16 = np.empty(x.shape, dtype=np.int16)
    for i in range(n_windows):
        if f[i] & FLAG_RESET_FILTER:
            st = reset_state(n_ch)
        if f[i] & FLAG_BYPASS_FILTER:
            y16[i] = x[i]
        else:
            y, st = filter_fast(x[i], profile.filter_coeffs, st, fmt, backend=backend)
            y16[i] = to_y16(y, fmt.state_frac)
    x8 = to_x8(y16, profile.input_shift)
    out = infer_batch(profile, x8)
    layers = {key: out[key] for key in LAYER_KEYS}
    return Expected(y16, x8, layers, out["score"]), st


# ----------------------------------------------------------------------------- packing


def pack_samples(samples: Any) -> np.ndarray:
    """H3 words of int16 windows ``(windows, n_channels, samples)``: time-major,
    channel-minor, two per word, window after window."""
    a = np.asarray(samples)
    if a.ndim != 3:
        raise ValueError(f"expected (windows, n_channels, samples), got {a.shape}")
    return np.concatenate(
        [pack_int16_words(w.T.reshape(-1)) for w in a] or [np.zeros(0, np.uint32)]
    )


def pack_x8(x8: Any) -> np.ndarray:
    """DEBUG_TAP words of int8 windows: time-major, channel-minor, four per word."""
    a = np.asarray(x8)
    if a.ndim != 3:
        raise ValueError(f"expected (windows, n_channels, samples), got {a.shape}")
    return np.concatenate([pack_int8_words(w.T.reshape(-1)) for w in a] or [np.zeros(0, np.uint32)])


def layer_words(layers: Mapping[str, np.ndarray], window: int) -> np.ndarray:
    """DEBUG_LAYERS data words of one window: each tensor channel-major, uint8, four per
    word, starting on a new word (H2, D51)."""
    return np.concatenate(
        [
            pack_int8_words(np.asarray(layers[key][window]).reshape(-1), signed=False)
            for key in LAYER_KEYS
        ]
    )


def _all_layer_words(layers: Mapping[str, np.ndarray]) -> np.ndarray:
    n = len(layers[LAYER_KEYS[0]])
    return np.concatenate([layer_words(layers, i) for i in range(n)] or [np.zeros(0, np.uint32)])


def _int32_bytes(values: Any) -> bytes:
    a = np.asarray(values, dtype=np.int64)
    if a.size and (int(a.min()) < -(1 << 31) or int(a.max()) > (1 << 31) - 1):
        raise ValueError("values outside int32")
    return a.astype("<i4").tobytes()


def _uint32_bytes(values: Any) -> bytes:
    a = np.asarray(values, dtype=np.int64)
    if a.size and (int(a.min()) < 0 or int(a.max()) > (1 << 32) - 1):
        raise ValueError("values outside uint32")
    return a.astype("<u4").tobytes()


# -------------------------------------------------------------------------- the files


def _layer_shapes(expected: Expected) -> dict[str, list[int]]:
    return {key: list(expected.layers[key].shape[1:]) for key in LAYER_KEYS}


def set_files(profile: Profile, samples: Any, flags: Any) -> tuple[dict[str, bytes], Expected]:
    """The bytes of every file of a set, and the expected outputs they hold."""
    x, f = _check_windows(profile, samples, flags)
    expected, _ = run_windows(profile, x, f)
    files = {
        "profile.bin": pack(profile),
        "input.bin": words_to_bytes(pack_samples(x)),
        "flags.bin": _uint32_bytes(f),
        "expected_y16.bin": words_to_bytes(pack_samples(expected.y16)),
        "expected_x8.bin": words_to_bytes(pack_x8(expected.x8)),
        "expected_layers.bin": words_to_bytes(_all_layer_words(expected.layers)),
        "expected_score.bin": _int32_bytes(expected.score),
    }
    return files, expected


def write_set(
    directory: Path,
    profile: Profile,
    samples: Any,
    flags: Any,
    *,
    description: str,
    source: Mapping[str, Any],
) -> dict[str, Any]:
    """Write one vector set to ``directory`` (created if needed); return its meta.json."""
    x, f = _check_windows(profile, samples, flags)
    files, expected = set_files(profile, x, f)
    n_windows, n_ch, width = x.shape
    layer_shapes = _layer_shapes(expected)
    layer_words_each = [-(-int(np.prod(s)) // 4) for s in layer_shapes.values()]
    meta: dict[str, Any] = {
        "format": FORMAT_VERSION,
        "name": Path(directory).name,
        "description": description,
        "windows": n_windows,
        "n_channels": n_ch,
        "window_samples": width,
        "arch_id": profile.arch_id,
        "profile_id": profile.profile_id,
        "input_shift": profile.input_shift,
        "shifts": list(profile.shifts),
        "default_alert_thresh": profile.default_alert_thresh,
        "flags": {
            "RESET_FILTER": FLAG_RESET_FILTER,
            "BYPASS_FILTER": FLAG_BYPASS_FILTER,
            "reset_windows": [int(i) for i in np.flatnonzero(f & FLAG_RESET_FILTER)],
            "bypass_windows": [int(i) for i in np.flatnonzero(f & FLAG_BYPASS_FILTER)],
        },
        "words_per_window": {
            "input": n_ch * width // 2,
            "expected_y16": n_ch * width // 2,
            "expected_x8": -(-n_ch * width // 4),
            "expected_layers": sum(layer_words_each),
            "expected_score": 1,
        },
        "layers": {
            "order": list(LAYER_KEYS),
            "shapes": layer_shapes,
            "words": layer_words_each,
            "element_order": "channel-major [c][t] (D51)",
        },
        "layout": {
            "input.bin": "H3: per window, for t, for c, int16; two per word, first in bits 15:0",
            "flags.bin": "uint32 per window; bit0 RESET_FILTER, bit1 BYPASS_FILTER (H1)",
            "expected_y16.bin": "FILTER_ONLY output, packed as input.bin",
            "expected_x8.bin": "DEBUG_TAP x8 words: per window, for t, for c, int8; four per "
            "word, first in bits 7:0",
            "expected_layers.bin": "DEBUG_LAYERS data words: conv1-pool, conv2-pool, conv3, g; "
            "uint8 channel-major, four per word, each tensor on a new word",
            "expected_score.bin": "int32 score per window; the score word of DEBUG_TAP and "
            "DEBUG_LAYERS",
        },
        "source": dict(source),
        "files": {
            name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for name, data in files.items()
        },
    }
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (directory / name).write_bytes(data)
    (directory / META).write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return meta


@dataclass(frozen=True, eq=False)
class VectorSet:
    """One set read back from disk."""

    meta: dict[str, Any]
    profile: Profile
    samples: np.ndarray  # int16 (windows, n_channels, samples)
    flags: np.ndarray  # int64 (windows,)
    y16: np.ndarray
    x8: np.ndarray
    layers: dict[str, np.ndarray]
    score: np.ndarray


def _unpack_samples(data: bytes, n: int, n_ch: int, width: int, *, bits: int) -> np.ndarray:
    words = bytes_to_words(data)
    count = n * n_ch * width
    if bits == 16:
        values = unpack_int16_words(words, count)
    else:
        values = unpack_int8_words(words, count)
    return values.reshape(n, width, n_ch).transpose(0, 2, 1)


def read_set(directory: Path) -> VectorSet:
    """Read a set, checking every file against the SHA-256 in its meta.json."""
    directory = Path(directory)
    try:
        meta = json.loads((directory / META).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise VectorSetError(f"{directory}: no readable {META} ({exc})") from exc
    data: dict[str, bytes] = {}
    for name in FILES:
        try:
            raw = (directory / name).read_bytes()
        except OSError as exc:
            raise VectorSetError(f"{directory}: missing {name}") from exc
        record = meta.get("files", {}).get(name, {})
        if hashlib.sha256(raw).hexdigest() != record.get("sha256"):
            raise VectorSetError(f"{directory / name}: SHA-256 differs from {META}")
        data[name] = raw
    n, n_ch, width = meta["windows"], meta["n_channels"], meta["window_samples"]
    profile = unpack(data["profile.bin"])
    samples = _unpack_samples(data["input.bin"], n, n_ch, width, bits=16).astype(np.int16)
    flags = np.frombuffer(data["flags.bin"], dtype="<u4").astype(np.int64)
    y16 = _unpack_samples(data["expected_y16.bin"], n, n_ch, width, bits=16).astype(np.int16)
    x8 = _unpack_samples(data["expected_x8.bin"], n, n_ch, width, bits=8).astype(np.int8)
    shapes = meta["layers"]["shapes"]
    words = bytes_to_words(data["expected_layers.bin"])
    per_window = meta["words_per_window"]["expected_layers"]
    if words.size != n * per_window:
        raise VectorSetError(f"{directory}: expected_layers.bin holds {words.size} words")
    layers: dict[str, list[np.ndarray]] = {key: [] for key in LAYER_KEYS}
    for i in range(n):
        pos = i * per_window
        for key, count in zip(LAYER_KEYS, meta["layers"]["words"], strict=True):
            size = int(np.prod(shapes[key]))
            values = unpack_int8_words(words[pos : pos + count], size, signed=False)
            layers[key].append(values.reshape(shapes[key]))
            pos += count
    score = np.frombuffer(data["expected_score.bin"], dtype="<i4").astype(np.int64)
    stacked = {
        key: np.stack(v) if v else np.zeros((0, *shapes[key]), np.int64)
        for key, v in layers.items()
    }
    return VectorSet(meta, profile, samples, flags, y16, x8, stacked, score)


def check_set(directory: Path) -> list[str]:
    """Recompute a set from its profile, input and flags; list every file that differs."""
    vs = read_set(directory)
    files, _ = set_files(vs.profile, vs.samples, vs.flags)
    problems = []
    for name, expected in files.items():
        if (Path(directory) / name).read_bytes() != expected:
            problems.append(name)
    return problems


def digest(metas: Sequence[Mapping[str, Any]]) -> str:
    """One SHA-256 over every file of several sets, by set name and file name."""
    lines = sorted(
        f"{m['name']}/{name} {rec['sha256']}" for m in metas for name, rec in m["files"].items()
    )
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
