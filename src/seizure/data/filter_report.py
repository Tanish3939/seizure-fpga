"""Checks and report for the fixed-point filter (SPEC.md, Phase 3).

- :func:`synthetic_eeg` is Task 3.3's test signal: 1/f noise, a 10 Hz rhythm, slow drift
  and strong 60 Hz hum, in int16 counts.
- :func:`snr_db` compares the integer filter with ``scipy.signal.sosfilt`` in float64
  (Task 3.3: at least 80 dB after the first 30 s).
- :func:`response_table`, :func:`measured_gain` and :func:`write_response_figure` give the
  float and fixed frequency responses; :func:`state_bound` the worst-case state (D37).
- :func:`render_filter_report` writes ``reports/phase3_filter.md`` from the results file.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

from seizure.golden.filter_fixed import N3_FORMAT, FilterFormat, filter_fast

__all__ = [
    "MEASURED_HZ",
    "SNR_MIN_DB",
    "SNR_SECONDS",
    "SNR_SKIP_S",
    "TABLE_HZ",
    "freq_response",
    "measured_gain",
    "quantised_sos",
    "render_filter_report",
    "response_table",
    "snr_db",
    "state_bound",
    "synthetic_eeg",
    "write_response_figure",
]

#: Task 3.3: the SNR target, the signal length and the settling time left out.
SNR_MIN_DB = 80.0
SNR_SECONDS = 600.0
SNR_SKIP_S = 30.0

# The synthetic signal, in int16 counts. At CHB-MIT's usual 0.39 µV per count these are
# about 31 µV RMS of background, a 20 µV alpha rhythm, 195 µV of drift and 98 µV of hum.
_PINK_RMS = 80.0
_ALPHA_HZ, _ALPHA_AMP = 10.0, 50.0
_DRIFT_HZ, _DRIFT_AMP = 0.02, 500.0
_HUM_AMP = 250.0


def synthetic_eeg(
    seconds: float, fs: float, rng: np.random.Generator, hum_hz: float = 60.0
) -> np.ndarray:
    """An EEG-like int16 signal: 1/f noise, a 10 Hz rhythm, slow drift and mains hum.

    The 1/f noise is white noise shaped in the frequency domain (power ∝ 1/f). The
    rhythm, drift and hum are sinusoids with random phases.
    """
    n = int(round(seconds * fs))
    if n < 2:
        raise ValueError(f"need at least 2 samples, got {n}")
    t = np.arange(n) / fs
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    spectrum = rng.standard_normal(freqs.size) + 1j * rng.standard_normal(freqs.size)
    spectrum[0] = 0.0
    spectrum[1:] /= np.sqrt(freqs[1:])
    pink = np.fft.irfft(spectrum, n)
    pink *= _PINK_RMS / pink.std()
    phases = rng.uniform(0.0, 2 * np.pi, size=3)
    x = (
        pink
        + _ALPHA_AMP * np.sin(2 * np.pi * _ALPHA_HZ * t + phases[0])
        + _DRIFT_AMP * np.sin(2 * np.pi * _DRIFT_HZ * t + phases[1])
        + _HUM_AMP * np.sin(2 * np.pi * hum_hz * t + phases[2])
    )
    return np.clip(np.round(x), -32768, 32767).astype(np.int16)


def snr_db(
    x16: np.ndarray,
    coeffs: np.ndarray,
    sos: np.ndarray,
    fs: float,
    *,
    skip_s: float = SNR_SKIP_S,
    fmt: FilterFormat = N3_FORMAT,
) -> float:
    """SNR of the integer filter against ``scipy.signal.sosfilt`` in float64, in dB.

    The reference filters ``x16`` with the float design ``sos``. The integer output is
    compared at the state scale, ``y / 2^16`` in counts, before N4 rounds it to int16;
    the error therefore holds both coefficient quantisation and rounding. The first
    ``skip_s`` seconds are left out while both filters settle.
    """
    x16 = np.asarray(x16, dtype=np.int16).reshape(-1)
    skip = int(round(skip_s * fs))
    if skip >= x16.size:
        raise ValueError("the signal is no longer than the settling time")
    y, _ = filter_fast(x16[None, :], coeffs, fmt=fmt)
    fixed = y[0, skip:] / float(1 << fmt.state_frac)
    ref = signal.sosfilt(np.ascontiguousarray(sos, dtype=np.float64), x16.astype(np.float64))
    ref = ref[skip:]
    noise = np.sum((fixed - ref) ** 2)
    return float(10.0 * np.log10(np.sum(ref**2) / noise)) if noise > 0 else float("inf")


def quantised_sos(coeffs: np.ndarray, frac: int = N3_FORMAT.coef_frac) -> np.ndarray:
    """The exact float64 SOS array of quantised coefficients ``[n, 5]``."""
    c = np.asarray(coeffs, dtype=np.float64) / float(1 << frac)
    return np.ascontiguousarray(np.hstack([c[:, :3], np.ones((c.shape[0], 1)), c[:, 3:]]))


def freq_response(sos: np.ndarray, freqs: np.ndarray, fs: float) -> np.ndarray:
    """Complex response of an SOS cascade at ``freqs`` Hz."""
    _, h = signal.sosfreqz(np.asarray(sos, dtype=np.float64), worN=np.asarray(freqs), fs=fs)
    return h


def measured_gain(
    coeffs: np.ndarray,
    freq: float,
    fs: float,
    *,
    amplitude: float = 8000.0,
    seconds: float = 40.0,
    fmt: FilterFormat = N3_FORMAT,
) -> float:
    """Gain of the integer filter at ``freq`` Hz, measured with a sine.

    The output over the second half of ``seconds`` is fitted by least squares with a
    sine and cosine at ``freq``; the gain is the fitted amplitude over the input's.
    """
    n = int(round(seconds * fs))
    t = np.arange(n) / fs
    x16 = np.round(amplitude * np.sin(2 * np.pi * freq * t)).astype(np.int16)
    y, _ = filter_fast(x16[None, :], coeffs, fmt=fmt)
    half = n // 2
    basis = np.column_stack(
        [np.sin(2 * np.pi * freq * t[half:]), np.cos(2 * np.pi * freq * t[half:])]
    )
    out = y[0, half:] / float(1 << fmt.state_frac)
    (a, b), *_ = np.linalg.lstsq(basis, out, rcond=None)
    inp, *_ = np.linalg.lstsq(basis, x16[half:].astype(np.float64), rcond=None)
    return float(np.hypot(a, b) / np.hypot(*inp))


# ------------------------------------------------------------------ responses for the report

#: The report's response range (Task 3.3 deliverable): 0.1 Hz to Nyquist.
RESPONSE_HZ = (0.1, 128.0)
#: Frequencies tabulated in the report.
TABLE_HZ = (
    0.1,
    0.25,
    0.5,
    1,
    2,
    4,
    8,
    10,
    13,
    20,
    30,
    40,
    45,
    50,
    55,
    59,
    60,
    61,
    65,
    80,
    100,
    128,
)
#: Frequencies at which the integer filter itself is measured with a sine.
MEASURED_HZ = (1.0, 4.0, 10.0, 20.0, 35.0, 59.0, 60.0, 61.0, 100.0)
#: Below this the report prints "< -100 dB".
_DB_FLOOR = -100.0


def _db(h: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return 20.0 * np.log10(np.abs(h))


def response_table(coeff_set: Mapping[str, Any], cfg: Any, fmt: FilterFormat) -> dict[str, Any]:
    """Float design against quantised coefficients: a table, the largest passband
    difference on a dense grid, and the integer filter's measured gain."""
    fs = float(cfg.data.fs)
    sos = np.asarray(coeff_set["sos_float"], dtype=np.float64)
    coeffs = np.asarray(coeff_set["coeffs"], dtype=np.int64)
    qsos = quantised_sos(coeffs, fmt.coef_frac)
    lo, hi = (float(v) for v in cfg.filter.bandpass_hz)
    grid = np.geomspace(lo, hi, 4000)
    diff = _db(freq_response(qsos, grid, fs)) - _db(freq_response(sos, grid, fs))
    worst = int(np.argmax(np.abs(diff)))
    at = np.asarray(TABLE_HZ, dtype=np.float64)
    hf, hq = freq_response(sos, at, fs), freq_response(qsos, at, fs)
    measured = []
    for hz in MEASURED_HZ:
        expected = float(np.abs(freq_response(qsos, np.array([hz]), fs))[0])
        measured.append(
            {
                "hz": hz,
                "fixed_gain": expected,
                "measured_gain": measured_gain(coeffs, hz, fs, fmt=fmt),
            }
        )
    return {
        "passband_hz": [lo, hi],
        "max_passband_diff_db": float(diff[worst]),
        "max_passband_diff_hz": float(grid[worst]),
        "table": [
            {"hz": float(f), "float_db": float(a), "fixed_db": float(b)}
            for f, a, b in zip(at, _db(hf), _db(hq), strict=True)
        ],
        "measured": measured,
    }


def state_bound(coeffs: np.ndarray, fmt: FilterFormat = N3_FORMAT, n: int = 40_000) -> dict:
    """The largest |y|, |s1| and |s2| any int16 input can produce (decision D37).

    Each state is a linear function of the input, so its worst case over inputs bounded
    by 2^15 · 2^state_frac is that bound times the l1 norm of the state's impulse
    response, computed here in float64 with the quantised coefficients.
    """
    c = np.asarray(coeffs, dtype=np.float64) / float(1 << fmt.coef_frac)
    u = np.zeros(n)
    u[0] = 1.0
    norms: dict[str, float] = {}
    for k, (b0, b1, b2, a1, a2) in enumerate(c, start=1):
        y, s1h, s2h = np.zeros(n), np.zeros(n), np.zeros(n)
        s1 = s2 = 0.0
        for i in range(n):
            yi = b0 * u[i] + s1
            s1 = b1 * u[i] - a1 * yi + s2
            s2 = b2 * u[i] - a2 * yi
            y[i], s1h[i], s2h[i] = yi, s1, s2
        for name, h in ((f"y{k}", y), (f"s1_{k}", s1h), (f"s2_{k}", s2h)):
            norms[name] = float(np.abs(h).sum())
        u = y
    peak = 2.0 ** (15 + fmt.state_frac)
    worst_name = max(norms, key=norms.get)
    worst = norms[worst_name] * peak
    return {
        "l1_norms": norms,
        "worst_state": worst_name,
        "worst_log2": math.log2(worst),
        "limit_log2": fmt.state_limit.bit_length() - 1,
        "saturation_log2": fmt.state_bits - 1,
    }


#: The figure's gain axis starts here; deeper values (the notch and the zero at Nyquist)
#: are drawn at the floor.
_FIGURE_FLOOR_DB = -80.0


def write_response_figure(
    path: Path,
    sos: np.ndarray,
    coeffs: np.ndarray,
    fs: float,
    passband: Sequence[float],
    *,
    notch_hz: float | None = None,
) -> None:
    """Two panels: the response from 0.1 Hz to Nyquist, float and fixed; and fixed minus
    float across the passband. The frequency grid is dense around ``notch_hz`` and holds
    it exactly, so the plotted notch reaches the floor of the axis as the real one does."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange = "#257de0", "#f47230"  # categorical slots 1 and 2 (light mode)
    ink, ink2, grid_ink = "#191919", "#666666", "#e6e6e6"
    qsos = quantised_sos(coeffs)
    f = np.geomspace(*RESPONSE_HZ, 3000)
    if notch_hz is not None:
        f = np.union1d(f, np.linspace(notch_hz - 3.0, notch_hz + 3.0, 1201))
    hf = np.maximum(_db(freq_response(sos, f, fs)), _FIGURE_FLOOR_DB)
    hq = np.maximum(_db(freq_response(qsos, f, fs)), _FIGURE_FLOOR_DB)
    lo, hi = passband
    fp = np.geomspace(lo, hi, 2000)
    d = _db(freq_response(qsos, fp, fs)) - _db(freq_response(sos, fp, fs))

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(8.0, 6.4), dpi=110, gridspec_kw={"height_ratios": [3, 2], "hspace": 0.45}
    )
    for ax in (top, bottom):
        ax.set_xscale("log")
        ax.grid(True, which="major", color=grid_ink, linewidth=0.8)
        ax.tick_params(colors=ink2, labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#bdbdbd")
    top.axvspan(lo, hi, color="#f3f3f3", zorder=0)
    top.text(math.sqrt(lo * hi), 2.0, "passband", ha="center", va="bottom", color=ink2, fontsize=9)
    top.plot(f, hf, color=blue, linewidth=1.6, label="Float design (float64)")
    top.plot(f, hq, color=orange, linewidth=1.6, linestyle=(0, (4, 3)), label="Fixed (Q2.24)")
    top.set_xlim(*RESPONSE_HZ)
    top.set_ylim(_FIGURE_FLOOR_DB, 6)
    top.set_ylabel("Gain (dB)", color=ink, fontsize=10)
    top.set_xlabel("Frequency (Hz)", color=ink, fontsize=10)
    top.set_title("Filter response, 0.1 to 128 Hz", color=ink, fontsize=11, loc="left")
    top.legend(frameon=False, fontsize=9, loc="lower left", labelcolor=ink)
    bottom.plot(fp, d * 1000.0, color=orange, linewidth=1.6)
    bottom.axhline(0.0, color="#9e9e9e", linewidth=0.8)
    bottom.set_xlim(lo, hi)
    bottom.set_ylabel("Fixed − float (mdB)", color=ink, fontsize=10)
    bottom.set_xlabel("Frequency (Hz)", color=ink, fontsize=10)
    bottom.set_title(
        f"Fixed minus float across the passband, {lo:g} to {hi:g} Hz",
        color=ink,
        fontsize=11,
        loc="left",
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


# ---------------------------------------------------------------------------- the report


def render_filter_report(results: Mapping[str, Any], results_path: str, figure: Path | str) -> str:
    """``reports/phase3_filter.md`` from the results of ``seizure filter-golden``."""
    r = results
    f = r["filter"]
    snr = r["snr"]
    resp = r["response"]
    bound = r["state_bound"]
    notch = f"{f['notch_hz']:g}"
    lines = [
        "# Phase 3: fixed-point filter golden model",
        "",
        "Research demonstrator, not a medical device. These numbers describe an engineering "
        "model of a digital filter on recorded EEG. They make no claim about predicting "
        "seizures for patients.",
        "",
        f"Generated by `seizure filter-golden` (`make filter-golden`) from `{results_path}`: "
        f"config sha256 `{r['config_sha256'][:12]}`, git commit `{r['git_commit']}`, seed "
        f"{r['seed']}, {r['generated_utc']}. Every number below is read from that file.",
        "",
        "## Filter (N3)",
        "",
        f"Three biquads per channel in direct form II transposed: a {notch} Hz notch "
        f"(Q {f['notch_q']:g}), then the two sections of SciPy's `butter("
        f"{f['bandpass_order']}, [{f['bandpass_hz'][0]:g}, {f['bandpass_hz'][1]:g}], "
        f"'bandpass', fs={f['fs']:g}, output='sos')`, a Butterworth band-pass of order "
        f"{2 * f['bandpass_order']}, in SciPy's order. Coefficients are Q2.{f['coef_frac_bits']} "
        f"({f['coef_frac_bits'] + 2}-bit signed, stored as int32). The input enters as "
        f"x16 · 2^{f['state_frac_bits']}; y, s1 and s2 saturate to {f['state_bits']}-bit "
        f"signed. The golden model checks that every state stays below "
        f"2^{f['state_limit_bits']} (decision D37). The filter resets at every file start.",
        "",
        *_coeff_table(r["coefficients"][notch], f"{notch} Hz notch"),
    ]
    other = [hz for hz in r["coefficients"] if hz != notch]
    for hz in other:
        c = r["coefficients"][hz]
        lines += [
            "",
            f"The {hz} Hz set (`{Path(c['path']).name}`) differs only in its notch section: "
            + ", ".join(f"{name} {v}" for name, v in zip(_NAMES, c["coeffs"][0], strict=True))
            + f"; pole radius {c['pole_radii'][0]:.6f}.",
        ]
    lines += [
        "",
        f"Saved to `{Path(r['coefficients'][notch]['path']).name}`"
        + "".join(f" and `{Path(r['coefficients'][hz]['path']).name}`" for hz in other)
        + " in the interim data folder (Task 3.1).",
        "",
        "## State range (decision D37)",
        "",
        f"For any int16 input, the largest possible magnitude of any state is "
        f"2^{bound['worst_log2']:.2f} ({bound['worst_state']}), from the l1 norms of the "
        f"state impulse responses. The int64 check fires at 2^{bound['limit_log2']} and the "
        f"hardware saturates at 2^{bound['saturation_log2']}, so neither is reached.",
        "",
        "## Frequency response",
        "",
        f"![Float and fixed frequency responses]({Path(figure).as_posix()})",
        "",
        f"Largest difference in the passband ({resp['passband_hz'][0]:g}–"
        f"{resp['passband_hz'][1]:g} Hz, 4,000 log-spaced points): "
        f"**{resp['max_passband_diff_db'] * 1000:+.2f} mdB** at "
        f'{resp["max_passband_diff_hz"]:.2f} Hz. "Fixed" is the exact response of the '
        "quantised coefficients; rounding inside the filter adds noise, not a change of "
        "response (see the SNR below and the measured gains).",
        "",
        "| Hz | Float (dB) | Fixed (dB) | Fixed − float (mdB) |",
        "|---:|---:|---:|---:|",
    ]
    for row in resp["table"]:
        lines.append(
            f"| {row['hz']:g} | {_fmt_db(row['float_db'])} | {_fmt_db(row['fixed_db'])} | "
            f"{_fmt_mdb(row['fixed_db'], row['float_db'])} |"
        )
    lines += [
        "",
        "The integer filter itself, driven by a sine of 8,000 counts for 40 s and fitted "
        "over the last 20 s, has the gain of the quantised coefficients:",
        "",
        "| Hz | Quantised response | Integer filter, measured | Difference |",
        "|---:|---:|---:|---:|",
    ]
    for m in resp["measured"]:
        lines.append(
            f"| {m['hz']:g} | {m['fixed_gain']:.6f} | {m['measured_gain']:.6f} | "
            f"{m['measured_gain'] - m['fixed_gain']:+.1e} |"
        )
    verdict = "passed" if snr["passed"] else "FAILED"
    lines += [
        "",
        "## SNR against float64 (Task 3.3)",
        "",
        f"{snr['seconds'] / 60:g} minutes of synthetic EEG-like signal (seed {snr['seed']}): "
        f"1/f noise of {_PINK_RMS:g} counts RMS, a {_ALPHA_HZ:g} Hz rhythm of "
        f"{_ALPHA_AMP:g} counts, {_DRIFT_HZ:g} Hz drift of {_DRIFT_AMP:g} counts and mains "
        f"hum of {_HUM_AMP:g} counts (about 31, 20, 195 and 98 µV at CHB-MIT's 0.39 µV per "
        "count). The golden model and `scipy.signal.sosfilt` with the unquantised float64 "
        f"design filter it; the outputs are compared at the state scale (y / 2^"
        f"{f['state_frac_bits']}, before N4 rounds to int16) after the first "
        f"{snr['skip_s']:g} s.",
        "",
        f"**SNR {snr['snr_db']:.1f} dB** with the {notch} Hz set and {notch} Hz hum; target "
        f"at least {snr['min_db']:g} dB: **{verdict}**."
        + "".join(
            f" With the {hz} Hz set and {hz} Hz hum: {snr[hz]:.1f} dB." for hz in other if hz in snr
        ),
        "",
        "## Filtered cache (Task 3.4)",
        "",
    ]
    cases = r["cases"]
    n_files = sum(c["files"] for c in cases.values())
    hours = sum(c["hours"] for c in cases.values())
    lines += [
        f"Every usable file of the {len(cases)} included cases ({n_files} files, "
        f"{hours:,.1f} h) is filtered from a reset at its start and stored as int16 y16 "
        "(N4) in `<interim>/<case>/filt/<file>.npy`, with a `manifest.json` naming the "
        f"coefficients. Windows that start in the first {f['settle_s']:g} s of a file are "
        "unsettled and left out of every fold (decision D38); the percentiles below skip "
        "those seconds too.",
        "",
        "## Amplitude and input shift per patient (Task 3.5)",
        "",
        f"Each fold's `input_shift` is the smallest s in [0, 15] for which the "
        f"{r['input_shift']['percentile']:g}th percentile of |y16|, over the samples its "
        "training windows cover (validation excluded, R2), divided by 2^s is at most 127. "
        "Saturation is the share of samples whose x8 = sat(rshift_round(y16, s), 8) is "
        "clipped, at the fold's shift: on its training samples, and on its test block. The "
        "test share is descriptive; nothing is chosen on it. Shifts and saturation pool "
        "the LOSO folds.",
        "",
        "| Case | Files | Hours | \\|y16\\| p50 | p99 | p99.9 | p99.99 | Max | At int16 rails "
        "| Shifts | Training saturation | Test saturation |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for case, c in cases.items():
        loso = [fd for fd in c["folds"] if fd["scheme"] == "loso"]
        shifts = sorted({fd["input_shift"] for fd in loso})
        p = c["abs_percentiles"]
        lines.append(
            f"| {case} | {c['files']} | {c['hours']:.1f} | {p['p50']:.0f} | {p['p99']:.0f} | "
            f"{p['p99.9']:.0f} | {p['p99.99']:.0f} | {c['max_abs']} | "
            f"{_pct(c['clipped_y16'])} | {', '.join(map(str, shifts))} | "
            f"{_pct(_pooled(loso, 'train'))} | {_pct(_pooled(loso, 'test'))} |"
        )
    lines += [
        "",
        "## Per-fold input shifts",
        "",
        "| Case | Fold | Training samples | \\|y16\\| p99.9 | Shift | Training saturation "
        "| Test samples | Test saturation |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for case, c in cases.items():
        for fd in c["folds"]:
            lines.append(
                f"| {case} | {fd['fold']} | {fd['train_samples']:,} | {fd['train_p999']:.1f} | "
                f"{fd['input_shift']} | {_pct(fd['train_saturated'])} | "
                f"{fd['test_samples']:,} | {_pct(fd['test_saturated'])} |"
            )
    return "\n".join(lines) + "\n"


_NAMES = ("b0", "b1", "b2", "a1", "a2")


def _coeff_table(c: Mapping[str, Any], notch_label: str) -> list[str]:
    labels = (f"1: {notch_label}", "2: band-pass", "3: band-pass")
    lines = [
        "| Section | b0 | b1 | b2 | a1 | a2 | Pole radius |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, q, sos, radius in zip(
        labels, c["coeffs"], c["sos_float"], c["pole_radii"], strict=True
    ):
        floats = [sos[0], sos[1], sos[2], sos[4], sos[5]]
        cells = " | ".join(f"{v} ({x:.6f})" for v, x in zip(q, floats, strict=True))
        lines.append(f"| {label} | {cells} | {radius:.6f} |")
    lines += [
        "",
        "Each cell is the Q2.24 integer, then the float64 design value it rounds.",
    ]
    return lines


def _fmt_db(v: float) -> str:
    return f"< {_DB_FLOOR:g}" if not v > _DB_FLOOR else f"{v:.3f}"


def _fmt_mdb(fixed: float, flt: float) -> str:
    if not (fixed > _DB_FLOOR and flt > _DB_FLOOR):
        return "–"
    return f"{(fixed - flt) * 1000:+.3f}"


def _pct(v: float) -> str:
    return f"{v * 100:.3f}%"


def _pooled(folds: Sequence[Mapping[str, Any]], role: str) -> float:
    n = sum(fd[f"{role}_samples"] for fd in folds)
    return sum(fd[f"{role}_saturated"] * fd[f"{role}_samples"] for fd in folds) / n if n else 0.0
