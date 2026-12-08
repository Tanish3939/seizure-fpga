"""Biquad design and coefficient quantisation for the fixed-point filter (N3, Task 3.1).

N3 fixes the filter as three biquads in this order:

1. a notch at ``filter.notch_hz`` with quality factor ``filter.notch_q``, as
   ``scipy.signal.iirnotch`` designs it;
2. and 3. the two sections of ``scipy.signal.butter(2, filter.bandpass_hz, 'bandpass',
   fs=data.fs, output='sos')``, in SciPy's order.

This package is NumPy-only, because ``make deploy`` copies it to the board (R11). So the
designs are written out here with NumPy, step by step as SciPy 1.17 computes them
(``_design_notch_peak_filter``, ``buttap``, ``lp2bp_zpk``, ``bilinear_zpk`` and
``zpk2sos`` with ``pairing='nearest'``). ``tests/golden/test_filter_coeffs.py`` checks
them against SciPy itself.

Quantisation (N3): ``c_int = floor(c × 2^24 + 0.5)``, which must fit 26-bit signed
(Q2.24), stored as int32 ``(b0, b1, b2, a1, a2)`` per section. ``a0`` is always 1.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "COEFF_FILE_VERSION",
    "N_SECTIONS",
    "butter_bandpass_sos",
    "coeffs_path",
    "design_sos",
    "load_coeffs",
    "notch_sos",
    "pole_radii",
    "quantize_sos",
    "save_coeffs",
]

#: N3: one notch and two band-pass sections.
N_SECTIONS = 3
#: N3 fixes ``butter(2, ...)``: a 4th-order band-pass, two biquads.
_BANDPASS_ORDER = 2
#: Version of the JSON written by :func:`save_coeffs`.
COEFF_FILE_VERSION = 1


def notch_sos(f0: float, q: float, fs: float) -> np.ndarray:
    """One SOS row ``[b0, b1, b2, 1, a1, a2]`` of the notch ``scipy.signal.iirnotch``
    designs for ``f0`` Hz with quality factor ``q`` at sampling rate ``fs``."""
    w0 = 2 * float(f0) / float(fs)
    if not 0.0 < w0 < 1.0:
        raise ValueError(f"the notch frequency must lie in (0, fs/2), got {f0} Hz at {fs} Hz")
    if not float(q) > 0:
        raise ValueError(f"the notch quality factor must be positive, got {q}")
    bw = w0 / float(q)
    bw = bw * math.pi
    w0 = w0 * math.pi
    beta = math.tan(bw / 2.0)  # SciPy's -3 dB simplification of Eqs. 11.3.4 and 11.3.19
    gain = 1.0 / (1.0 + beta)
    b = gain * np.asarray([1.0, -2.0 * math.cos(w0), 1.0])
    a = np.asarray([1.0, -2.0 * gain * math.cos(w0), (2.0 * gain - 1.0)])
    return np.concatenate([b, a])


def butter_bandpass_sos(order: int, band: tuple[float, float], fs: float) -> np.ndarray:
    """The SOS array of ``scipy.signal.butter(order, band, 'bandpass', fs=fs,
    output='sos')``, one row per section, for an even ``order``."""
    if order < 2 or order % 2:
        # An odd order gives a real prototype pole, which this port does not pair.
        raise ValueError(f"the band-pass order must be even and at least 2, got {order}")
    wn = np.asarray(band, dtype=np.float64) / (float(fs) / 2)
    if wn.shape != (2,) or not 0.0 < wn[0] < wn[1] < 1.0:
        raise ValueError(f"the band must satisfy 0 < low < high < fs/2, got {band} at {fs} Hz")

    # Analog Butterworth prototype (buttap): no zeros, gain 1.
    m = np.arange(-order + 1, order, 2, dtype=np.float64)
    p = -np.exp(1j * np.pi * m / (2 * order))

    # Pre-warp (iirfilter, with fs normalised to 2).
    warped = 2 * 2.0 * np.tan(np.pi * wn / 2.0)
    bw = float(warped[1] - warped[0])
    wo = float(np.sqrt(warped[0] * warped[1]))

    # Low-pass to band-pass (lp2bp_zpk).
    degree = p.size
    p_lp = (p * bw / 2).astype(np.complex128)
    p_bp = np.concatenate((p_lp + np.sqrt(p_lp**2 - wo**2), p_lp - np.sqrt(p_lp**2 - wo**2)))
    z_bp = np.zeros(degree, dtype=np.complex128)
    k_bp = 1.0 * bw**degree

    # Bilinear transform (bilinear_zpk, fs = 2).
    fs2 = 2.0 * 2.0
    z_z = np.concatenate(((fs2 + z_bp) / (fs2 - z_bp), -np.ones(degree)))
    p_z = (fs2 + p_bp) / (fs2 - p_bp)
    k_z = k_bp * np.real(np.prod(fs2 - z_bp) / np.prod(fs2 - p_bp))
    return _zpk2sos_nearest(z_z, p_z, float(k_z))


def design_sos(cfg: Any, *, notch_hz: float | None = None) -> np.ndarray:
    """The float64 SOS array ``[3, 6]`` of N3: the notch, then the two band-pass sections.

    ``cfg`` is the project :class:`~seizure.config.Config`; this module does not import
    it, so that it stays NumPy-only. ``notch_hz`` overrides ``cfg.filter.notch_hz``, for
    the 50 Hz set.
    """
    f = cfg.filter
    if f.bandpass_order != _BANDPASS_ORDER:
        raise ValueError(
            f"N3 fixes three biquads, so filter.bandpass_order must be {_BANDPASS_ORDER}, "
            f"got {f.bandpass_order}"
        )
    hz = f.notch_hz if notch_hz is None else notch_hz
    fs = float(cfg.data.fs)
    notch = notch_sos(hz, f.notch_q, fs)
    bandpass = butter_bandpass_sos(f.bandpass_order, tuple(f.bandpass_hz), fs)
    return np.vstack([notch, bandpass])


def quantize_sos(sos: np.ndarray, frac: int = 24) -> np.ndarray:
    """Q2.24 coefficients: int32 ``[n, 5]`` holding ``(b0, b1, b2, a1, a2)`` (N3).

    Each is ``floor(c × 2^frac + 0.5)`` and must fit ``frac + 2``-bit signed (26 bits for
    Q2.24). Every section must have ``a0 == 1``.
    """
    sos = np.asarray(sos, dtype=np.float64)
    if sos.ndim != 2 or sos.shape[1] != 6:
        raise ValueError(f"expected an SOS array of shape (n, 6), got {sos.shape}")
    if not np.all(np.isfinite(sos)):
        raise ValueError("SOS coefficients must be finite")
    if not np.all(sos[:, 3] == 1.0):
        raise ValueError(f"every section needs a0 == 1, got {sos[:, 3].tolist()}")
    if not 1 <= int(frac) <= 52:
        raise ValueError(f"frac must lie in [1, 52], got {frac}")
    scaled = np.floor(sos[:, [0, 1, 2, 4, 5]] * float(2**frac) + 0.5)
    lo, hi = -(2 ** (frac + 1)), 2 ** (frac + 1) - 1
    if scaled.min() < lo or scaled.max() > hi:
        raise ValueError(
            f"a coefficient does not fit {frac + 2}-bit signed (Q2.{frac}): "
            f"range [{int(scaled.min())}, {int(scaled.max())}], allowed [{lo}, {hi}]"
        )
    return scaled.astype(np.int32, order="C")


def pole_radii(coeffs: np.ndarray, frac: int = 24) -> np.ndarray:
    """Largest pole radius of each section of quantised coefficients ``[n, 5]``."""
    c = np.asarray(coeffs, dtype=np.float64) / float(2**frac)
    return np.asarray([np.abs(np.roots([1.0, a1, a2])).max() for a1, a2 in c[:, 3:5]])


def coeffs_path(interim: Path, notch_hz: float) -> Path:
    """``<interim>/filter_coeffs_60hz.json`` (Task 3.1), or ``_50hz`` for a 50 Hz notch."""
    return Path(interim) / f"filter_coeffs_{float(notch_hz):g}hz.json"


def save_coeffs(
    path: Path, coeffs: np.ndarray, sos: np.ndarray, *, frac_bits: int, meta: dict | None = None
) -> None:
    """Write quantised coefficients, the float design they came from and ``meta``.

    The file is replaced atomically, so a crash never leaves half a file behind.
    """
    coeffs = np.asarray(coeffs)
    if coeffs.shape != (N_SECTIONS, 5):
        raise ValueError(f"expected {N_SECTIONS} sections of 5 coefficients, got {coeffs.shape}")
    data = {
        "version": COEFF_FILE_VERSION,
        **(meta or {}),
        "frac_bits": int(frac_bits),
        "layout": ["b0", "b1", "b2", "a1", "a2"],
        "coeffs": [[int(v) for v in row] for row in coeffs],
        "sos_float": [[float(v) for v in row] for row in np.asarray(sos, dtype=np.float64)],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def load_coeffs(path: Path) -> np.ndarray:
    """The int32 ``[3, 5]`` coefficients saved by :func:`save_coeffs`, checked."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("version") != COEFF_FILE_VERSION:
        raise ValueError(f"{path}: version {data.get('version')} is not {COEFF_FILE_VERSION}")
    coeffs = np.asarray(data["coeffs"], dtype=np.int64)
    frac = int(data["frac_bits"])
    if coeffs.shape != (N_SECTIONS, 5):
        raise ValueError(f"{path}: expected {N_SECTIONS} sections of 5, got {coeffs.shape}")
    if coeffs.min() < -(2 ** (frac + 1)) or coeffs.max() > 2 ** (frac + 1) - 1:
        raise ValueError(f"{path}: a coefficient does not fit {frac + 2}-bit signed")
    return coeffs.astype(np.int32)


def _cplx_pairs(values: np.ndarray, kind: str) -> np.ndarray:
    """One member (positive imaginary part) of each conjugate pair, as SciPy's
    ``_cplxreal`` returns them: sorted by real part and averaged with their partner."""
    values = np.asarray(values, dtype=np.complex128)
    tol = 100 * np.finfo(np.float64).eps * np.abs(values)
    if np.any(np.abs(values.imag) <= tol):
        raise ValueError(f"this port pairs complex {kind} only; a {kind[:-1]} is real")
    values = values[np.lexsort((np.abs(values.imag), values.real))]
    positive = values[values.imag > 0]
    negative = values[values.imag < 0]
    if positive.size != negative.size:
        raise ValueError(f"the {kind} do not come in conjugate pairs")
    out = []
    remaining = list(negative)
    for v in positive:
        j = int(np.argmin([abs(v - w.conjugate()) for w in remaining]))
        partner = remaining.pop(j)
        if abs(v - partner.conjugate()) > 100 * np.finfo(np.float64).eps * abs(v):
            raise ValueError(f"the {kind} do not come in conjugate pairs")
        out.append((v + partner.conjugate()) / 2)
    return np.asarray(out, dtype=np.complex128)


def _zpk2sos_nearest(z: np.ndarray, p: np.ndarray, k: float) -> np.ndarray:
    """SciPy's ``zpk2sos(z, p, k, pairing='nearest')`` for poles in complex conjugate
    pairs and real zeros, one zero pair per pole pair.

    Sections are filled from the last: each takes the remaining pole closest to the unit
    circle and the two real zeros nearest to it. The gain goes into the first section.
    """
    zeros = np.sort(np.real(np.asarray(z, dtype=np.complex128)))
    if np.any(np.abs(np.imag(np.asarray(z, dtype=np.complex128))) > 0):
        raise ValueError("this port pairs real zeros only")
    poles = _cplx_pairs(p, "poles")
    if zeros.size != 2 * poles.size:
        raise ValueError("this port needs two real zeros per pole pair")
    n_sections = poles.size
    sos = np.zeros((n_sections, 6))
    for si in range(n_sections - 1, -1, -1):
        worst = int(np.argmin(np.abs(1 - np.abs(poles))))
        p1 = poles[worst]
        poles = np.delete(poles, worst)
        z1_idx = int(np.argsort(np.abs(zeros - p1), kind="stable")[0])
        z1 = zeros[z1_idx]
        zeros = np.delete(zeros, z1_idx)
        z2_idx = int(np.argsort(np.abs(zeros - p1), kind="stable")[0])
        z2 = zeros[z2_idx]
        zeros = np.delete(zeros, z2_idx)
        b = np.real(np.poly([z1, z2]))
        a = np.real(np.poly(np.asarray([p1, p1.conjugate()])))
        sos[si] = np.concatenate([b, a])
    sos[0][:3] *= k
    return sos
