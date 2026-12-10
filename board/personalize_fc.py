"""On-board refit of the final layer (SPEC.md, Task 6.5; stretch goal G7).

The accelerator's FEATURES mode returns each window's head vector ``g``: 32 unsigned
8-bit integers, conv3's rounded global average (N6), in units of the FC input scale
``S_g`` (conv3's activation scale, a power of two the host records with each profile).
From such vectors and their labels, :func:`personalize_fc` refits the classifier on the
board and loads it:

1. :func:`fit_logistic` fits a 2-class logistic regression to ``x = g · S_g``, the
   features in real units: weights ``w`` and bias ``b`` minimising

       sum_i c(y_i) · log(1 + exp(-s_i (w · x_i + b))) + (l2 / 2) · |w|^2,

   with ``s_i = +1`` for preictal (label 1), ``-1`` for interictal (label 0), and the
   balanced class weights ``c(y) = n / (2 n_y)``. The bias is not penalised. Newton's
   method with a backtracking line search runs to machine precision; the problem is
   strictly convex once both classes are present.
2. :func:`quantize_fc` turns the logit into the FC layer, whose score is
   ``z1 - z0`` (N6): ``W = [-w/2, +w/2]`` and biases ``[-b/2, +b/2]``, so the score is
   the logit. Weights take the scale ``S_W = 2^-f``, f the largest integer keeping
   ``max|W| / S_W <= 127``, and become ``round(W / S_W)``; biases take the scale
   ``S_W · S_g`` and become ``round(b_k / (S_W · S_g))`` as int32. Rounding is half to
   even, as Phase 5's export rounds.
3. :func:`patch_fc` writes the new FC weights and biases into the current profile blob
   (H4): the FC section is the 16 words of int8 weights ``[2][32]`` and the 2 bias words
   just before the CRC. Every other byte stays as it was; the CRC (``zlib.crc32`` of
   everything before it) is recomputed. ``personalize_fc`` then hands the blob to
   ``load``, the board driver's profile loader.

Standard library and NumPy only (R11). The FC layer's layout is fixed by H4 for every
variant and channel count, so the patcher needs no layer table.
"""

from __future__ import annotations

import struct
import zlib
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

__all__ = [
    "FC_BIAS_WORDS",
    "FC_WEIGHT_WORDS",
    "FcFit",
    "FcPatchError",
    "fc_section",
    "fit_logistic",
    "patch_fc",
    "personalize_fc",
    "quantize_fc",
]

MAGIC = 0x31505A53  # "SZP1" (H4)
VERSION = 1
HEAD_CHANNELS = 32  # length of g (N6)
N_CLASSES = 2
WEIGHT_MAX = 127  # int8 weights lie in [-127, 127] (N5)
FC_WEIGHT_WORDS = N_CLASSES * HEAD_CHANNELS // 4  # int8 packed four per word
FC_BIAS_WORDS = N_CLASSES
_TAIL_BYTES = 4 * (FC_WEIGHT_WORDS + FC_BIAS_WORDS + 1)  # FC section and CRC
_INT32 = (-(1 << 31), (1 << 31) - 1)
#: The largest power-of-two exponent tried for S_W; weights that small do not occur.
_MAX_FRAC = 60
#: Newton's method: below this Newton decrement (relative to the objective) the line
#: search stops and this many full steps finish the fit to machine precision.
_NEAR = 1e-10
_POLISH_STEPS = 2


class FcPatchError(ValueError):
    """The blob or the new FC layer cannot be used."""


@dataclass(frozen=True)
class FcFit:
    """A refit FC layer: the logistic regression, its integers and the patched blob."""

    w: np.ndarray  # float64 [32], per unit of x = g · S_g
    b: float
    frac_bits: int  # f, with S_W = 2^-f
    weights: np.ndarray  # int64 [2][32], in [-127, 127]
    biases: np.ndarray  # int64 [2], int32 range
    iterations: int
    blob: bytes


def _check_features(g: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    g = np.asarray(g)
    y = np.asarray(labels)
    if g.ndim != 2 or g.shape[1] != HEAD_CHANNELS:
        raise FcPatchError(f"expected features [n, {HEAD_CHANNELS}], got {g.shape}")
    if y.shape != (g.shape[0],):
        raise FcPatchError(f"expected {g.shape[0]} labels, got {y.shape}")
    if not np.all((y == 0) | (y == 1)):
        raise FcPatchError("labels must be 0 (interictal) or 1 (preictal)")
    if np.count_nonzero(y == 0) == 0 or np.count_nonzero(y == 1) == 0:
        raise FcPatchError("the features must hold both classes")
    return g.astype(np.float64), y.astype(np.int64)


def _objective(theta: np.ndarray, x1: np.ndarray, y: np.ndarray, c: np.ndarray, l2: float) -> float:
    t = x1 @ theta
    # log(1 + exp(-s t)) for s = 2y - 1, computed without overflow
    margin = np.where(y == 1, t, -t)
    loss = np.logaddexp(0.0, -margin)
    w = theta[:-1]
    return float(np.sum(c * loss) + 0.5 * l2 * np.dot(w, w))


def fit_logistic(
    x: np.ndarray, labels: np.ndarray, *, l2: float, max_iter: int = 100
) -> tuple[np.ndarray, float, int]:
    """Weights, bias and Newton iterations of the class-weighted, L2-penalised logistic
    regression of ``labels`` (0 or 1) on the features ``x`` (see the module docstring)."""
    x, y = _check_features(x, labels)
    if not l2 > 0:
        raise FcPatchError(f"the L2 weight must be positive, got {l2}")
    n = y.size
    counts = np.bincount(y, minlength=2)
    c = (n / (2.0 * counts))[y]
    x1 = np.hstack([x, np.ones((n, 1))])
    ridge = np.full(x1.shape[1], l2)
    ridge[-1] = 0.0
    theta = np.zeros(x1.shape[1])
    value = _objective(theta, x1, y, c, l2)
    polishing = 0  # full Newton steps taken once the line search has nothing left to do
    iterations = 0
    while iterations < max_iter:
        iterations += 1
        t = x1 @ theta
        p = 0.5 * (1.0 + np.tanh(0.5 * t))  # sigmoid, without overflow
        grad = x1.T @ (c * (p - y)) + ridge * theta
        h = (x1 * (c * p * (1.0 - p))[:, None]).T @ x1 + np.diag(ridge)
        try:
            step = np.linalg.solve(h, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(h, grad, rcond=None)[0]
        decrement = float(grad @ step)  # the Newton decrement squared, >= 0
        if polishing or decrement <= _NEAR * max(1.0, abs(value)):
            # Near the optimum Newton's method converges quadratically and every full step
            # helps, while rounding hides the objective's decrease from a line search.
            theta = theta - step
            polishing += 1
            if polishing == _POLISH_STEPS:
                break
            continue
        size = 1.0
        trial = theta - step
        trial_value = _objective(trial, x1, y, c, l2)
        while trial_value > value - 1e-4 * size * decrement and size > 1e-12:
            size *= 0.5
            trial = theta - size * step
            trial_value = _objective(trial, x1, y, c, l2)
        if trial_value >= value:  # rounding hides any decrease: finish with full steps
            theta = theta - step
            polishing = 1
            continue
        theta, value = trial, trial_value
    return theta[:-1].copy(), float(theta[-1]), iterations


def quantize_fc(w: np.ndarray, b: float, s_g: float) -> tuple[np.ndarray, np.ndarray, int]:
    """The FC layer of the logit ``w · x + b`` on ``x = g · s_g`` as integers: weights
    ``[2][32]`` at ``S_W = 2^-f`` and biases ``[2]`` at ``S_W · s_g``; returns them and f."""
    w = np.asarray(w, dtype=np.float64)
    if w.shape != (HEAD_CHANNELS,):
        raise FcPatchError(f"expected {HEAD_CHANNELS} weights, got {w.shape}")
    if not (s_g > 0 and np.log2(s_g) == np.round(np.log2(s_g))):
        raise FcPatchError(f"S_g must be a power of two, got {s_g}")
    if not (np.all(np.isfinite(w)) and np.isfinite(b)):
        raise FcPatchError("the logistic regression did not give finite values")
    fc = np.stack([-w / 2.0, w / 2.0])
    bias = np.asarray([-b / 2.0, b / 2.0])
    largest = float(np.max(np.abs(fc)))
    if largest == 0.0:
        f = 0
    else:
        # The largest f with largest · 2^f <= 127.
        f = int(np.floor(np.log2(WEIGHT_MAX / largest)))
        while largest * 2.0 ** (f + 1) <= WEIGHT_MAX:
            f += 1
        while largest * 2.0**f > WEIGHT_MAX:
            f -= 1
        f = min(f, _MAX_FRAC)
    s_w = 2.0**-f
    weights = np.rint(fc / s_w).astype(np.int64)
    biases = np.rint(bias / (s_w * s_g)).astype(np.int64)
    if np.abs(weights).max() > WEIGHT_MAX:
        raise FcPatchError("a weight leaves [-127, 127]")
    if biases.min() < _INT32[0] or biases.max() > _INT32[1]:
        raise FcPatchError("a bias does not fit int32; S_g is too small for this bias")
    return weights, biases, f


def fc_section(blob: bytes) -> tuple[np.ndarray, np.ndarray]:
    """The FC weights ``[2][32]`` and biases ``[2]`` of a profile blob (checked)."""
    _check_blob(blob)
    tail = blob[-_TAIL_BYTES:-4]
    weights = np.frombuffer(tail[: 4 * FC_WEIGHT_WORDS], dtype=np.int8).astype(np.int64)
    biases = np.frombuffer(tail[4 * FC_WEIGHT_WORDS :], dtype="<i4").astype(np.int64)
    return weights.reshape(N_CLASSES, HEAD_CHANNELS), biases


def _check_blob(blob: bytes) -> None:
    if len(blob) % 4 or len(blob) < 4 * 9 + _TAIL_BYTES:
        raise FcPatchError(f"a blob of {len(blob)} bytes is not a profile")
    magic, version, total = struct.unpack_from("<III", blob, 0)
    if magic != MAGIC:
        raise FcPatchError(f"bad magic 0x{magic:08X}")
    if version != VERSION:
        raise FcPatchError(f"unsupported blob version {version}")
    if total * 4 != len(blob):
        raise FcPatchError(f"the header gives {total} words, the blob holds {len(blob) // 4}")
    (crc,) = struct.unpack_from("<I", blob, len(blob) - 4)
    if crc != zlib.crc32(blob[:-4]):
        raise FcPatchError("the blob's CRC does not match its contents")


def patch_fc(blob: bytes, weights: np.ndarray, biases: np.ndarray) -> bytes:
    """``blob`` with its FC weights and biases replaced and the CRC recomputed; every
    other byte is unchanged."""
    _check_blob(blob)
    weights = np.asarray(weights)
    biases = np.asarray(biases)
    if weights.shape != (N_CLASSES, HEAD_CHANNELS):
        raise FcPatchError(
            f"expected FC weights [{N_CLASSES}][{HEAD_CHANNELS}], got {weights.shape}"
        )
    if biases.shape != (N_CLASSES,):
        raise FcPatchError(f"expected {N_CLASSES} FC biases, got {biases.shape}")
    if weights.size and (weights.min() < -WEIGHT_MAX or weights.max() > WEIGHT_MAX):
        raise FcPatchError("FC weights must lie in [-127, 127] (N5)")
    if biases.min() < _INT32[0] or biases.max() > _INT32[1]:
        raise FcPatchError("FC biases must fit int32")
    body = (
        blob[:-_TAIL_BYTES]
        + weights.astype(np.int8).tobytes()  # four per word, first value in bits 7:0 (H4)
        + biases.astype("<i4").tobytes()
    )
    return body + struct.pack("<I", zlib.crc32(body))


def personalize_fc(
    blob: bytes,
    g: np.ndarray,
    labels: np.ndarray,
    *,
    s_g: float,
    l2: float,
    load: Callable[[bytes], object] | None = None,
) -> FcFit:
    """Refit the FC layer of ``blob`` on FEATURES-mode vectors ``g`` (``[n, 32]``
    integers) and ``labels``, patch the blob and, given ``load``, load it."""
    g = np.asarray(g)
    if g.ndim == 2 and g.size and (g.min() < 0 or g.max() > 255):
        raise FcPatchError("FEATURES vectors hold unsigned 8-bit values")
    w, b, iterations = fit_logistic(np.asarray(g, dtype=np.float64) * s_g, labels, l2=l2)
    weights, biases, f = quantize_fc(w, b, s_g)
    patched = patch_fc(blob, weights, biases)
    if load is not None:
        load(patched)
    return FcFit(w, b, f, weights, biases, iterations, patched)
