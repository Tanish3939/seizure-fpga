"""The integer CNN: the hardware's exact arithmetic (N5-N7, N10). NumPy-only.

- :func:`infer` scores one window, :func:`infer_batch` many at once and
  :func:`infer_ref` one window with plain loops, as the slow reference the tests compare
  against (R13).
- Each returns ``conv1``, ``conv2``, ``conv3``, ``g``, ``z`` and ``score``. ``conv1`` and
  ``conv2`` are taken after their pooling and ``conv3`` has no pool in any variant: the
  three tensors ``DEBUG_LAYERS`` returns (H2). Activations are uint8 values, ``z`` the
  two int32 logits and ``score`` = ``sat(z1 - z0, 32)``.

Arithmetic (N5, N6): each layer computes ``acc = b + sum w·a`` with out-of-range inputs
read as 0, then ``q = sat(rshift_round(acc, s_l), 8, unsigned)``, then max-pools groups
of ``pool`` values, dropping any remainder. The head is
``g = sat(rshift_round(sum_t a3, 5), 8, unsigned)`` and ``z = b_fc + W·g``. Values are
int64 throughout, and every accumulator and logit is checked to fit int32 (N7):
:class:`Int32RangeError` otherwise.

:func:`infer_batch` gathers each layer's inputs im2col-style and multiplies them with
the weights in one matrix product. When the operands' bounds prove that every partial
sum is an integer below 2^53 in magnitude, the product runs in float64, which holds such
integers exactly; otherwise it runs in int64. Either way the result is the exact integer.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .arch import HEAD_CHANNELS, HEAD_LENGTH, HEAD_SHIFT, Layer, arch_layers, conv_out_len
from .blob import Profile
from .fixed import rshift_round, sat

__all__ = ["KEYS", "Int32RangeError", "infer", "infer_batch", "infer_ref"]

#: Keys of every result, in the order DEBUG_LAYERS streams the tensors (H2).
KEYS = ("conv1", "conv2", "conv3", "g", "z", "score")

_INT32_MIN, _INT32_MAX = -(1 << 31), (1 << 31) - 1
_FLOAT_EXACT = 1 << 53
_CHUNK = 256


class Int32RangeError(AssertionError):
    """An accumulator or logit left int32, which N7 rules out for valid profiles."""


def _check_int32(a: np.ndarray, name: str) -> None:
    if a.size and (int(a.min()) < _INT32_MIN or int(a.max()) > _INT32_MAX):
        raise Int32RangeError(f"{name} leaves int32: range [{int(a.min())}, {int(a.max())}] (N7)")


def _input(profile: Profile, x8: Any, batched: bool) -> np.ndarray:
    x = np.asarray(x8)
    ndim = 3 if batched else 2
    if x.ndim != ndim:
        shape = "(batch, n_channels, samples)" if batched else "(n_channels, samples)"
        raise ValueError(f"x8 must have shape {shape}, got {x.shape}")
    if x.dtype.kind not in "iu":
        raise TypeError(f"x8 must hold integers, got dtype {x.dtype}")
    if x.shape[-2] != profile.n_channels:
        raise ValueError(f"x8 has {x.shape[-2]} channels, the profile {profile.n_channels}")
    if x.size and (int(x.min()) < -128 or int(x.max()) > 127):
        raise ValueError("x8 has values outside int8")
    return x.astype(np.int64)


def _check_head(a3: np.ndarray) -> None:
    if a3.shape[-2:] != (HEAD_CHANNELS, HEAD_LENGTH):
        raise ValueError(
            f"conv3 gives {a3.shape[-2:]}, the head needs ({HEAD_CHANNELS}, {HEAD_LENGTH}); "
            "the window length does not suit this variant"
        )


# ----------------------------------------------------------------------------- batched


def _exact_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a @ b`` for int64 matrices, exactly."""
    bound = int(np.abs(a).max(initial=0)) * int(np.abs(b).max(initial=0)) * a.shape[1]
    if bound < _FLOAT_EXACT:
        return (a.astype(np.float64) @ b.astype(np.float64)).astype(np.int64)
    return a @ b


def _conv_batch(a: np.ndarray, w: np.ndarray, b: np.ndarray, layer: Layer) -> np.ndarray:
    """``acc`` of N5 for inputs ``(B, C, L)``: int64 ``(B, O, T)``."""
    n, c, length = a.shape
    o, _, k = w.shape
    t = conv_out_len(length, layer)
    padded = np.zeros((n, c, length + 2 * layer.pad), dtype=np.int64)
    padded[:, :, layer.pad : layer.pad + length] = a
    # Position in the padded input of tap k of output t: t·stride + k·dil (N5's index + pad).
    idx = np.arange(t)[:, None] * layer.stride + np.arange(k)[None, :] * layer.dilation
    cols = padded[:, :, idx]  # (B, C, T, K)
    cols = cols.transpose(0, 2, 1, 3).reshape(n * t, c * k)
    acc = _exact_matmul(cols, w.reshape(o, c * k).T).reshape(n, t, o).transpose(0, 2, 1)
    return acc + b[None, :, None]


def _forward(profile: Profile, x: np.ndarray) -> dict[str, np.ndarray]:
    a = x
    out: dict[str, np.ndarray] = {}
    for i, layer in enumerate(arch_layers(profile.arch_id)):
        acc = _conv_batch(a, profile.weights[i], profile.biases[i], layer)
        _check_int32(acc, f"conv{i + 1} accumulator")
        q = sat(rshift_round(acc, profile.shifts[i]), 8, signed=False)
        if layer.pool > 1:
            n, o, t = q.shape
            kept = t // layer.pool
            q = q[:, :, : kept * layer.pool].reshape(n, o, kept, layer.pool).max(axis=3)
        out[f"conv{i + 1}"] = q
        a = q
    _check_head(a)
    g = sat(rshift_round(a.sum(axis=2), HEAD_SHIFT), 8, signed=False)
    z = _exact_matmul(g, profile.weights[3].T) + profile.biases[3][None, :]
    _check_int32(z, "FC logit")
    out["g"] = g
    out["z"] = z
    out["score"] = sat(z[:, 1] - z[:, 0], 32, signed=True)
    return out


def infer_batch(profile: Profile, x8_batch: Any, *, chunk: int = _CHUNK) -> dict[str, np.ndarray]:
    """Score windows ``(B, n_channels, samples)``: each key gets a leading batch axis.

    Bit-exact with :func:`infer_ref` (tested). ``chunk`` windows are processed at a time
    to bound memory.
    """
    x = _input(profile, x8_batch, batched=True)
    if chunk < 1:
        raise ValueError(f"chunk must be positive, got {chunk}")
    parts = [_forward(profile, x[a : a + chunk]) for a in range(0, x.shape[0], chunk)]
    if not parts:
        empty = _forward(profile, np.zeros((1, *x.shape[1:]), dtype=np.int64))
        return {key: value[:0] for key, value in empty.items()}
    return {key: np.concatenate([p[key] for p in parts]) for key in KEYS}


def infer(profile: Profile, x8: Any) -> dict[str, Any]:
    """Score one window ``(n_channels, samples)``; ``score`` comes back as an int."""
    x = _input(profile, x8, batched=False)
    out = _forward(profile, x[None])
    result: dict[str, Any] = {key: out[key][0] for key in KEYS}
    result["score"] = int(result["score"])
    return result


# --------------------------------------------------------------------------- reference


def _conv_ref(a: np.ndarray, w: np.ndarray, b: np.ndarray, layer: Layer) -> np.ndarray:
    """N5 written out: for each output time and tap, the input index and its bounds."""
    c, length = a.shape
    o, _, k = w.shape
    t_out = conv_out_len(length, layer)
    acc = np.zeros((o, t_out), dtype=np.int64)
    for t in range(t_out):
        column = b.copy()
        for tap in range(k):
            i = t * layer.stride + tap * layer.dilation - layer.pad
            if 0 <= i < length:  # out-of-range inputs read as 0
                column += w[:, :, tap] @ a[:, i]
        acc[:, t] = column
    return acc


def _pool_ref(q: np.ndarray, pool: int) -> np.ndarray:
    o, t = q.shape
    return np.array(
        [
            [max(int(v) for v in q[ch, j * pool : (j + 1) * pool]) for j in range(t // pool)]
            for ch in range(o)
        ],
        dtype=np.int64,
    ).reshape(o, t // pool)


def infer_ref(profile: Profile, x8: Any) -> dict[str, Any]:
    """Slow reference for one window: loops over outputs and taps, scalar head."""
    a = _input(profile, x8, batched=False)
    out: dict[str, Any] = {}
    for i, layer in enumerate(arch_layers(profile.arch_id)):
        acc = _conv_ref(a, profile.weights[i], profile.biases[i], layer)
        _check_int32(acc, f"conv{i + 1} accumulator")
        q = np.array(
            [
                [sat(rshift_round(int(v), profile.shifts[i]), 8, signed=False) for v in row]
                for row in acc
            ],
            dtype=np.int64,
        ).reshape(acc.shape)
        if layer.pool > 1:
            q = _pool_ref(q, layer.pool)
        out[f"conv{i + 1}"] = q
        a = q
    _check_head(a)
    g = [sat(rshift_round(sum(int(v) for v in row), HEAD_SHIFT), 8, signed=False) for row in a]
    w_fc, b_fc = profile.weights[3], profile.biases[3]
    z = [int(b_fc[j]) + sum(int(w_fc[j, ch]) * g[ch] for ch in range(len(g))) for j in range(2)]
    _check_int32(np.asarray(z, dtype=np.int64), "FC logit")
    out["g"] = np.asarray(g, dtype=np.int64)
    out["z"] = np.asarray(z, dtype=np.int64)
    out["score"] = sat(z[1] - z[0], 32, signed=True)
    return out
