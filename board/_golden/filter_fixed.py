"""Integer DF2T filter: the bit-exact model of the hardware filter (N3, N4, Task 3.2).

Per channel, three sections in series. Each section has two state registers ``s1`` and
``s2``. The first section's input is ``x = x16 · 2^16``; each section's ``y`` is the next
section's ``x``:

    y  = R(b0·x) + s1                 then y  saturates to 40-bit signed
    s1 = R(b1·x - a1·y) + s2          then s1 saturates to 40-bit signed
    s2 = R(b2·x - a2·y)               then s2 saturates to 40-bit signed
    R(p) = (p + 2^23) >> 24           (rshift_round by the coefficient fraction, N1)

``s1`` takes the ``s2`` of the previous sample, and both take the saturated ``y``. A reset
zeroes every state.

- :func:`filter_ref` is the obviously-correct reference: Python integers, one sample at a
  time, every saturation spelled out, nothing that can overflow.
- :func:`filter_fast` is the same arithmetic in int64: a numba loop, or a NumPy loop
  when numba is absent or not asked for. numba is imported only when its backend is
  picked, so the board, which always asks for NumPy, never imports it (R11). int64 is
  safe only while every state stays
  below 2^37 in magnitude (decision D37; N3 wrote 2^38), so it checks that and raises
  :class:`StateRangeError` otherwise. No int16 input comes near: with the N3
  coefficients, states peak at 2^32.3.
- :func:`to_y16` and :func:`to_x8` are N4's two steps from the filter to the CNN input.

The 24, 16 and 40 above are ``filter.coef_frac_bits``, ``filter.state_frac_bits`` and
``filter.state_bits``; :class:`FilterFormat` carries them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .fixed import rshift_round, sat

#: The numba module once :func:`_numba` has imported it, ``None`` before that or if it is
#: not installed. It is imported on first demand, not here, so code that asks only for
#: the NumPy backend never imports it: the board (R11, Phase 9).
numba: Any = None
_numba_imported = False

__all__ = [
    "BACKENDS",
    "N3_FORMAT",
    "FilterFormat",
    "StateRangeError",
    "filter_fast",
    "filter_ref",
    "have_numba",
    "reset_state",
    "to_x8",
    "to_y16",
]

#: Sections per channel (N3).
_SECTIONS = 3
#: ``filter_fast`` backends; ``None`` picks numba when it is installed.
BACKENDS = ("numba", "numpy")
#: The widest input shift N4 allows.
_MAX_INPUT_SHIFT = 15


class StateRangeError(AssertionError):
    """A filter state reached the bound of D37, beyond which int64 could overflow."""


@dataclass(frozen=True)
class FilterFormat:
    """The integer format of N3: coefficient fraction bits, state fraction bits and the
    saturating state width."""

    coef_frac: int = 24  # Q2.24 coefficients
    state_frac: int = 16  # x = x16 · 2^16
    state_bits: int = 40  # y, s1 and s2 saturate to 40-bit signed

    def __post_init__(self) -> None:
        if not 1 <= self.coef_frac <= 40:
            raise ValueError(f"coef_frac must lie in [1, 40], got {self.coef_frac}")
        if not 0 <= self.state_frac <= 40:
            raise ValueError(f"state_frac must lie in [0, 40], got {self.state_frac}")
        if not 16 + self.state_frac <= self.state_bits <= 63:
            raise ValueError(
                f"state_bits must hold an int16 sample at 2^{self.state_frac} and fit int64, "
                f"got {self.state_bits}"
            )
        if 61 - self.coef_frac <= 15 + self.state_frac:
            raise ValueError("the state bound 2^(61 - coef_frac) must exceed every input sample")

    @classmethod
    def from_config(cls, cfg: Any) -> FilterFormat:
        """The format of ``cfg.filter`` (``cfg`` is the project Config)."""
        f = cfg.filter
        return cls(f.coef_frac_bits, f.state_frac_bits, f.state_bits)

    @property
    def coef_bits(self) -> int:
        """Signed width of a coefficient: 26 bits for Q2.24."""
        return self.coef_frac + 2

    @property
    def state_min(self) -> int:
        return -(1 << (self.state_bits - 1))

    @property
    def state_max(self) -> int:
        return (1 << (self.state_bits - 1)) - 1

    @property
    def state_limit(self) -> int:
        """Every state must stay below this in magnitude (D37): 2^37 for Q2.24.

        A coefficient is below 2^(coef_frac + 1) in magnitude, so with states below
        2^(61 - coef_frac) a sum of two products stays below 2^63.
        """
        return 1 << (61 - self.coef_frac)


#: The format N3 specifies (and ``configs/default.yaml`` holds).
N3_FORMAT = FilterFormat()


def _numba() -> Any:
    """numba, imported the first time it is needed; ``None`` if it is not installed."""
    global numba, _numba_imported
    if not _numba_imported:
        _numba_imported = True
        try:
            import numba as module
        except ImportError:  # pragma: no cover - numba is installed on the host
            module = None
        numba = module
    return numba


def have_numba() -> bool:
    """Whether :func:`filter_fast` can use its numba backend (this imports numba)."""
    return _numba() is not None


def reset_state(n_channels: int) -> np.ndarray:
    """A zeroed filter state for ``n_channels`` channels: int64 ``(n_channels, 3, 2)``."""
    return np.zeros((int(n_channels), _SECTIONS, 2), dtype=np.int64)


# ---------------------------------------------------------------------------- reference


def filter_ref(
    x16: Sequence[int],
    coeffs: Any,
    state: Sequence[Sequence[int]] | None = None,
    fmt: FilterFormat = N3_FORMAT,
) -> tuple[list[int], list[list[int]]]:
    """Filter one channel of int16 samples with Python integers, one sample at a time.

    ``coeffs`` holds three sections of ``(b0, b1, b2, a1, a2)``; ``state`` holds three
    ``[s1, s2]`` pairs, or ``None`` for a reset. Returns the last section's ``y`` for
    every sample, in the state domain (``x16 · 2^16`` scale), and the new state. There is
    no range check: the 40-bit saturation applies to any state.
    """
    sections = _ref_coeffs(coeffs, fmt)
    st = [[0, 0] for _ in range(_SECTIONS)] if state is None else _ref_state(state)
    frac = fmt.coef_frac
    out: list[int] = []
    for v in x16:
        if not isinstance(v, (int, np.integer)) or isinstance(v, (bool, np.bool_)):
            raise TypeError(f"x16 must hold integers, got {type(v).__name__}")
        if not -32768 <= int(v) <= 32767:
            raise ValueError(f"x16 value {int(v)} is outside int16")
        x = int(v) * (1 << fmt.state_frac)
        for k in range(_SECTIONS):
            b0, b1, b2, a1, a2 = sections[k]
            s1, s2 = st[k]
            y = rshift_round(b0 * x, frac) + s1
            y = sat(y, fmt.state_bits, signed=True)
            new_s1 = rshift_round(b1 * x - a1 * y, frac) + s2
            new_s1 = sat(new_s1, fmt.state_bits, signed=True)
            new_s2 = rshift_round(b2 * x - a2 * y, frac)
            new_s2 = sat(new_s2, fmt.state_bits, signed=True)
            st[k] = [new_s1, new_s2]
            x = y
        out.append(x)
    return out, st


def _ref_coeffs(coeffs: Any, fmt: FilterFormat) -> list[tuple[int, ...]]:
    rows = [[_as_int(c, "coeffs") for c in row] for row in coeffs]
    if len(rows) != _SECTIONS or any(len(r) != 5 for r in rows):
        raise ValueError(f"coeffs must be {_SECTIONS} sections of 5 integers")
    bound = 1 << (fmt.coef_bits - 1)
    if any(not -bound <= c < bound for r in rows for c in r):
        raise ValueError(f"coefficients must fit {fmt.coef_bits}-bit signed")
    return [tuple(r) for r in rows]


def _ref_state(state: Sequence[Sequence[int]]) -> list[list[int]]:
    st = [[_as_int(v, "state") for v in pair] for pair in state]
    if len(st) != _SECTIONS or any(len(pair) != 2 for pair in st):
        raise ValueError(f"state must be {_SECTIONS} pairs [s1, s2]")
    return st


def _as_int(v: Any, name: str) -> int:
    if not isinstance(v, (int, np.integer)) or isinstance(v, (bool, np.bool_)):
        raise TypeError(f"{name} must hold integers, got {type(v).__name__}")
    return int(v)


# ------------------------------------------------------------------------------ fast path


def filter_fast(
    x16: np.ndarray,
    coeffs: Any,
    state: np.ndarray | None = None,
    fmt: FilterFormat = N3_FORMAT,
    *,
    backend: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter int16 samples ``(n_channels, n)`` in int64; bit-exact with :func:`filter_ref`.

    ``state`` is int64 ``(n_channels, 3, 2)`` (``[channel][section] = [s1, s2]``), or
    ``None`` for a reset; it is not modified. Returns int64 ``y`` of the input's shape, in
    the state domain, and the new state. Raises :class:`StateRangeError` if any state
    reaches :attr:`FilterFormat.state_limit` in magnitude, on input or while filtering.
    """
    x = np.asarray(x16)
    if x.ndim != 2:
        raise ValueError(f"x16 must have shape (n_channels, n), got {x.shape}")
    if x.dtype.kind not in "iu":
        raise TypeError(f"x16 must hold integers, got dtype {x.dtype}")
    if x.dtype != np.int16:
        if x.size and (int(x.min()) < -32768 or int(x.max()) > 32767):
            raise ValueError("x16 has values outside int16")
        x = x.astype(np.int16)
    c = _fast_coeffs(coeffs, fmt)
    st = reset_state(x.shape[0]) if state is None else _fast_state(state, x.shape[0])
    limit = fmt.state_limit
    if st.size and int(np.abs(st).max()) >= limit:
        raise StateRangeError(f"the initial filter state reaches 2^{limit.bit_length() - 1}")
    name = _pick_backend(backend)
    y = np.empty(x.shape, dtype=np.int64)
    if x.size:
        x = np.ascontiguousarray(x)
        args = (x, c, st, y, fmt.coef_frac, fmt.state_frac, fmt.state_min, fmt.state_max, limit)
        if name == "numba":
            bad = _numba_kernel()(*args)
        else:
            bad = _numpy_loop(*args)
        if bad[0] >= 0:
            raise StateRangeError(
                f"a filter state reached 2^{limit.bit_length() - 1} in magnitude at channel "
                f"{bad[0]}, sample {bad[1]} (decisions D37); the int64 model is not valid there"
            )
    return y, st


def _fast_coeffs(coeffs: Any, fmt: FilterFormat) -> np.ndarray:
    c = np.asarray(coeffs)
    if c.shape != (_SECTIONS, 5):
        raise ValueError(f"coeffs must have shape ({_SECTIONS}, 5), got {c.shape}")
    if c.dtype.kind not in "iu":
        raise TypeError(f"coeffs must hold integers, got dtype {c.dtype}")
    c = c.astype(np.int64)
    bound = 1 << (fmt.coef_bits - 1)
    if int(c.min()) < -bound or int(c.max()) >= bound:
        raise ValueError(f"coefficients must fit {fmt.coef_bits}-bit signed")
    return np.ascontiguousarray(c)


def _fast_state(state: np.ndarray, n_channels: int) -> np.ndarray:
    s = np.asarray(state)
    if s.shape != (n_channels, _SECTIONS, 2):
        raise ValueError(f"state must have shape ({n_channels}, {_SECTIONS}, 2), got {s.shape}")
    if s.dtype.kind not in "iu":
        raise TypeError(f"state must hold integers, got dtype {s.dtype}")
    return np.array(s, dtype=np.int64, copy=True, order="C")


def _pick_backend(backend: str | None) -> str:
    if backend is None:
        return "numba" if _numba() is not None else "numpy"
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    if backend == "numba" and _numba() is None:
        raise RuntimeError("the numba backend needs numba, which is not installed")
    return backend


def _kernel(x16, coeffs, state, y, coef_frac, state_frac, lo, hi, limit):  # noqa: ANN001, ANN202
    """The loop numba compiles: channels, then samples, then sections.

    Updates ``state`` and fills ``y`` in place. Returns ``(channel, sample)`` of the first
    state at or beyond ``limit`` in magnitude, or ``(-1, -1)``. It stops there, before an
    out-of-range state can enter a product.
    """
    n_ch, n = x16.shape
    half = np.int64(1) << np.int64(coef_frac - 1)
    shift = np.int64(coef_frac)
    up = np.int64(state_frac)
    for ch in range(n_ch):
        for i in range(n):
            x = np.int64(x16[ch, i]) << up
            for k in range(3):
                b0 = coeffs[k, 0]
                b1 = coeffs[k, 1]
                b2 = coeffs[k, 2]
                a1 = coeffs[k, 3]
                a2 = coeffs[k, 4]
                yk = ((b0 * x + half) >> shift) + state[ch, k, 0]
                yk = min(max(yk, lo), hi)
                if yk >= limit or yk <= -limit:
                    return ch, i
                s1 = ((b1 * x - a1 * yk + half) >> shift) + state[ch, k, 1]
                s1 = min(max(s1, lo), hi)
                s2 = (b2 * x - a2 * yk + half) >> shift
                s2 = min(max(s2, lo), hi)
                if s1 >= limit or s1 <= -limit or s2 >= limit or s2 <= -limit:
                    return ch, i
                state[ch, k, 0] = s1
                state[ch, k, 1] = s2
                x = yk
            y[ch, i] = x
    return -1, -1


_compiled = None


def _numba_kernel():  # noqa: ANN202
    """The compiled kernel, built on first use (and cached on disk by numba)."""
    global _compiled
    if _compiled is None:
        _compiled = _numba().njit(cache=True, nogil=True)(_kernel)
    return _compiled


def _numpy_loop(x16, coeffs, state, y, coef_frac, state_frac, lo, hi, limit):  # noqa: ANN001, ANN202
    """The same arithmetic as :func:`_kernel` in NumPy: a loop over samples, vectorised
    across channels. Slow, but it needs nothing beyond NumPy."""
    half = np.int64(1) << np.int64(coef_frac - 1)
    shift = np.int64(coef_frac)
    lo, hi, limit = np.int64(lo), np.int64(hi), np.int64(limit)
    c = coeffs
    for i in range(x16.shape[1]):
        x = x16[:, i].astype(np.int64) << np.int64(state_frac)
        for k in range(3):
            yk = np.clip(((c[k, 0] * x + half) >> shift) + state[:, k, 0], lo, hi)
            bad = np.flatnonzero(np.abs(yk) >= limit)
            if bad.size:
                return int(bad[0]), i
            s1 = np.clip(((c[k, 1] * x - c[k, 3] * yk + half) >> shift) + state[:, k, 1], lo, hi)
            s2 = np.clip((c[k, 2] * x - c[k, 4] * yk + half) >> shift, lo, hi)
            bad = np.flatnonzero((np.abs(s1) >= limit) | (np.abs(s2) >= limit))
            if bad.size:
                return int(bad[0]), i
            state[:, k, 0] = s1
            state[:, k, 1] = s2
            x = yk
        y[:, i] = x
    return -1, -1


# -------------------------------------------------------------------------------- N4


def to_y16(y: Any, state_frac: int = N3_FORMAT.state_frac) -> Any:
    """N4, step 1: ``sat(rshift_round(y, 16), 16, signed=True)``, the filtered int16 signal.

    Arrays come back as int16, scalars as Python ints.
    """
    out = sat(rshift_round(_int_input(y), state_frac), 16, signed=True)
    return out if isinstance(out, int) else out.astype(np.int16)


def to_x8(y16: Any, input_shift: int) -> Any:
    """N4, step 2: ``sat(rshift_round(y16, input_shift), 8, signed=True)``, the CNN input.

    ``input_shift`` is the patient's shift in [0, 15]. Arrays come back as int8, scalars
    as Python ints.
    """
    if not isinstance(input_shift, (int, np.integer)) or isinstance(input_shift, bool):
        raise TypeError(f"input_shift must be an integer, got {type(input_shift).__name__}")
    if not 0 <= int(input_shift) <= _MAX_INPUT_SHIFT:
        raise ValueError(f"input_shift must lie in [0, {_MAX_INPUT_SHIFT}], got {input_shift}")
    v = _int_input(y16)
    if isinstance(v, np.ndarray) and v.size and (int(v.min()) < -32768 or int(v.max()) > 32767):
        raise ValueError("y16 has values outside int16")
    if not isinstance(v, np.ndarray) and not -32768 <= int(v) <= 32767:
        raise ValueError(f"y16 value {int(v)} is outside int16")
    out = sat(rshift_round(v, int(input_shift)), 8, signed=True)
    return out if isinstance(out, int) else out.astype(np.int8)


def _int_input(v: Any) -> Any:
    """Lists become int64 arrays; integer scalars and arrays pass through."""
    if isinstance(v, (list, tuple)):
        return np.asarray(v, dtype=np.int64)
    return v
