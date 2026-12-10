"""The filtered int16 cache and the per-fold input shift (SPEC.md, Tasks 3.1, 3.4 and 3.5).

``seizure filter-golden`` (``make filter-golden``):

1. Designs the N3 filter for the configured notch and for 50 Hz, quantises both and
   saves them to ``<interim>/filter_coeffs_60hz.json`` and ``_50hz.json`` (Task 3.1).
2. Checks the SNR against float64 on the synthetic EEG-like signal (Task 3.3).
3. For every included case and usable segment, resets the filter, filters the whole
   segment with the golden model and stores ``y16`` as
   ``<interim>/<case>/filt/<file>.npy``: int16, ``(channels, samples)``, memory-mappable
   (Task 3.4). ``filt/manifest.json`` records the coefficients that made them.
4. For every fold, chooses ``input_shift`` on the samples its training windows cover
   (Task 3.5, R2), and measures how often x8 would saturate there and on the test block.
5. Writes ``<results>/filter/results.json`` and the report (``reports/phase3_filter.md``).

Percentiles come from exact histograms of the int16 values, with linear interpolation
between order statistics (NumPy's default method), computed in rational arithmetic.
"""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from seizure.config import Config
from seizure.data.build import provenance
from seizure.data.filter_report import (
    SNR_MIN_DB,
    SNR_SECONDS,
    SNR_SKIP_S,
    render_filter_report,
    response_table,
    snr_db,
    state_bound,
    synthetic_eeg,
    write_response_figure,
)
from seizure.data.splits import load_folds, rows_from_ranges
from seizure.data.timeline import Timeline
from seizure.data.windows import WindowParams, load_windows
from seizure.eval.report import write_report, write_results
from seizure.golden.filter_coeffs import (
    coeffs_path,
    design_sos,
    load_coeffs,
    pole_radii,
    quantize_sos,
    save_coeffs,
)
from seizure.golden.filter_fixed import FilterFormat, filter_fast, reset_state, to_y16
from seizure.golden.fixed import rshift_round

__all__ = [
    "CHUNK_SAMPLES",
    "DEFAULT_REPORT",
    "INPUT_SHIFT_PERCENTILE",
    "CaseFilterRun",
    "FilterError",
    "FoldShift",
    "abs_histogram",
    "choose_input_shift",
    "coverage",
    "filter_case",
    "filter_segment",
    "hist_percentile",
    "percentile_name",
    "run_filter_golden",
    "saturated_count",
    "shift_for_percentile",
]

log = logging.getLogger(__name__)

DEFAULT_REPORT = Path("reports/phase3_filter.md")
RESULTS_FILE = Path("filter") / "results.json"
FIGURE_FILE = Path("figures") / "phase3_filter_response.png"
#: Task 3.5: the shift fits the 99.9th percentile of |y16| into int8.
INPUT_SHIFT_PERCENTILE = Fraction(999, 10)
#: Percentiles of |y16| in the report.
REPORT_PERCENTILES = (Fraction(50), Fraction(99), Fraction(999, 10), Fraction(9999, 100))
#: Samples per filter call: bounds the int64 output buffer at 8 MB per channel.
CHUNK_SAMPLES = 1 << 20
#: N4: the CNN input x8 is int8, and its input shift lies in [0, 15].
_X8_MIN, _X8_MAX = -128, 127
_MAX_SHIFT = 15
#: Signed int16 values, the index of every histogram here.
_N_VALUES = 1 << 16
_OFFSET = 1 << 15
MANIFEST_VERSION = 1


class FilterError(RuntimeError):
    """A case could not be filtered, or the gate's checks failed."""


@dataclass(frozen=True)
class FoldShift:
    """Task 3.5 for one fold."""

    fold: str
    scheme: str
    input_shift: int
    train_samples: int  # channel samples the training windows cover
    train_p999: float  # 99.9th percentile of |y16| there
    train_saturated: float  # share of them that saturate x8 at this shift
    test_samples: int  # channel samples of the test block's settled windows
    test_saturated: float  # share of them that saturate x8 (descriptive only)


@dataclass(frozen=True)
class CaseFilterRun:
    case: str
    files: int
    hours: float  # filtered recording time
    settled_samples: int  # channel samples from settle_s on in each file
    abs_percentiles: dict[str, float]  # of |y16| over the settled samples
    max_abs: int
    clipped_y16: float  # share of settled samples at the int16 rails
    folds: tuple[FoldShift, ...]
    seconds: float


# ------------------------------------------------------------------- histogram helpers


def signed_histogram(y16: np.ndarray) -> np.ndarray:
    """Counts of every int16 value, index ``v + 32768``."""
    y16 = np.asarray(y16)
    if y16.dtype != np.int16:
        raise TypeError(f"expected int16 samples, got {y16.dtype}")
    return np.bincount(y16.reshape(-1).astype(np.int32) + _OFFSET, minlength=_N_VALUES).astype(
        np.int64
    )


def abs_histogram(signed_hist: np.ndarray) -> np.ndarray:
    """Counts of every |y16| in [0, 32768] from a signed histogram."""
    h = np.asarray(signed_hist, dtype=np.int64)
    if h.shape != (_N_VALUES,):
        raise ValueError(f"expected a histogram of {_N_VALUES} int16 values, got {h.shape}")
    out = np.zeros(_OFFSET + 1, dtype=np.int64)
    out[:_OFFSET] = h[_OFFSET:]  # v = 0 … 32767
    out[1:] += h[:_OFFSET][::-1]  # v = -1 … -32768
    return out


def hist_percentile(abs_hist: np.ndarray, q: Fraction | int | float) -> Fraction:
    """The ``q``-th percentile of the values counted by ``abs_hist`` (value = index).

    Linear interpolation between order statistics, as ``numpy.percentile`` does by
    default, but in exact rational arithmetic.
    """
    h = np.asarray(abs_hist, dtype=np.int64)
    n = int(h.sum())
    if n == 0:
        raise ValueError("no samples to take a percentile of")
    q = Fraction(q)
    if not 0 <= q <= 100:
        raise ValueError(f"the percentile must lie in [0, 100], got {q}")
    pos = q / 100 * (n - 1)
    lo = math.floor(pos)
    cum = np.cumsum(h)
    x_lo = int(np.searchsorted(cum, lo, side="right"))
    x_hi = int(np.searchsorted(cum, min(lo + 1, n - 1), side="right"))
    return x_lo + (pos - lo) * (x_hi - x_lo)


def choose_input_shift(abs_hist: np.ndarray, q: Fraction = INPUT_SHIFT_PERCENTILE) -> int:
    """Task 3.5: the smallest s in [0, 15] with ``percentile(|y16|, q) / 2^s <= 127``."""
    return shift_for_percentile(hist_percentile(abs_hist, q))


def shift_for_percentile(p: Fraction | float) -> int:
    """Task 3.5's rule for a known percentile ``p`` of |y16|: the smallest s in [0, 15]
    with ``p / 2^s <= 127``."""
    for s in range(_MAX_SHIFT + 1):
        if p <= _X8_MAX * (1 << s):
            return s
    raise AssertionError(f"no shift fits percentile {float(p)}; int16 values cannot do this")


def percentile_name(q: Fraction = INPUT_SHIFT_PERCENTILE) -> str:
    """The key of percentile ``q`` in a case's ``abs_percentiles`` (``"p99.9"`` for the
    input-shift percentile)."""
    return _pname(q)


def saturated_count(signed_hist: np.ndarray, shift: int) -> int:
    """How many counted y16 values saturate x8 = sat(rshift_round(y16, shift), 8) (N4)."""
    values = np.arange(-_OFFSET, _OFFSET, dtype=np.int64)
    x = rshift_round(values, int(shift))
    return int(np.asarray(signed_hist, dtype=np.int64)[(x < _X8_MIN) | (x > _X8_MAX)].sum())


def coverage(starts: np.ndarray, width: int, n_samples: int) -> np.ndarray:
    """Mask over a segment's samples: True where some window ``[start, start + width)``
    covers the sample."""
    starts = np.asarray(starts, dtype=np.int64)
    if starts.size and (starts.min() < 0 or starts.max() + width > n_samples):
        raise ValueError("windows run past the segment")
    delta = np.zeros(n_samples + 1, dtype=np.int64)
    np.add.at(delta, starts, 1)
    np.add.at(delta, starts + width, -1)
    return np.cumsum(delta[:-1]) > 0


# ---------------------------------------------------------------------------- filtering


def filter_segment(raw16: np.ndarray, coeffs: np.ndarray, fmt: FilterFormat) -> np.ndarray:
    """``y16`` of one segment: the filter reset at its start, then run over all of it in
    chunks of :data:`CHUNK_SAMPLES` with the state carried over (Task 3.4)."""
    if raw16.dtype != np.int16 or raw16.ndim != 2:
        raise ValueError(f"expected int16 (channels, samples), got {raw16.dtype} {raw16.shape}")
    n_ch, n = raw16.shape
    out = np.empty((n_ch, n), dtype=np.int16)
    state = reset_state(n_ch)
    for lo in range(0, n, CHUNK_SAMPLES):
        y, state = filter_fast(np.asarray(raw16[:, lo : lo + CHUNK_SAMPLES]), coeffs, state, fmt)
        out[:, lo : lo + CHUNK_SAMPLES] = to_y16(y, fmt.state_frac)
    return out


def filter_case(case: str, cfg: Config, coeffs: np.ndarray) -> CaseFilterRun:
    """Filter every usable segment of one case into its cache, and do Task 3.5 per fold."""
    began = time.monotonic()
    interim = Path(cfg.paths.interim) / case
    processed = Path(cfg.paths.processed) / case
    timeline = Timeline.load(interim / "timeline.json")
    train, stream = load_windows(processed / "windows.npz")
    _, folds, _ = load_folds(processed / "folds.json")
    fmt = FilterFormat.from_config(cfg)
    width = cfg.data.window_samples
    settle = WindowParams.from_config(cfg).settle_samples
    raw_dir, filt_dir = interim / "raw", interim / "filt"
    filt_dir.mkdir(parents=True, exist_ok=True)

    train_by_fold = [train[rows_from_ranges(f.train_rows)] for f in folds]
    test_by_fold = [stream[rows_from_ranges(f.test_stream_rows)] for f in folds]
    hist_all = np.zeros(_N_VALUES, dtype=np.int64)
    hist_train = np.zeros((len(folds), _N_VALUES), dtype=np.int64)
    hist_test = np.zeros((len(folds), _N_VALUES), dtype=np.int64)
    files: list[dict[str, Any]] = []
    total_samples = 0
    for seg_idx, segment in enumerate(timeline.segments):
        if not segment.usable:
            continue
        raw = np.load(timeline.cache_path(raw_dir, seg_idx), mmap_mode="r", allow_pickle=False)
        if raw.shape != (len(timeline.channels), segment.n_samples):
            raise FilterError(
                f"{case}/{segment.file}: raw cache shape {raw.shape} does not match the "
                f"timeline ({len(timeline.channels)}, {segment.n_samples})"
            )
        y16 = filter_segment(raw, coeffs, fmt)
        path = filt_dir / f"{segment.stem}.npy"
        _save_npy(path, y16)
        files.append({"file": segment.file, "samples": int(segment.n_samples)})
        total_samples += segment.n_samples
        hist_all += signed_histogram(y16[:, settle:])
        for f in range(len(folds)):
            for table, hist in ((train_by_fold[f], hist_train), (test_by_fold[f], hist_test)):
                starts = table["start_sample"][table["seg_idx"] == seg_idx]
                if starts.size:
                    mask = coverage(starts, width, segment.n_samples)
                    hist[f] += signed_histogram(y16[:, mask])
    _write_manifest(filt_dir / "manifest.json", case, coeffs, fmt, files, cfg)

    shifts = []
    fixed = cfg.quant.input_shift
    for f, fold in enumerate(folds):
        abs_train = abs_histogram(hist_train[f])
        shift = choose_input_shift(abs_train) if fixed == "auto" else int(fixed)
        n_train, n_test = int(hist_train[f].sum()), int(hist_test[f].sum())
        shifts.append(
            FoldShift(
                fold=fold.name,
                scheme=fold.scheme,
                input_shift=shift,
                train_samples=n_train,
                train_p999=float(hist_percentile(abs_train, INPUT_SHIFT_PERCENTILE)),
                train_saturated=saturated_count(hist_train[f], shift) / n_train,
                test_samples=n_test,
                test_saturated=saturated_count(hist_test[f], shift) / n_test if n_test else 0.0,
            )
        )
    abs_all = abs_histogram(hist_all)
    n_all = int(hist_all.sum())
    return CaseFilterRun(
        case=case,
        files=len(files),
        hours=total_samples / cfg.data.fs / 3600.0,
        settled_samples=n_all,
        abs_percentiles={_pname(q): float(hist_percentile(abs_all, q)) for q in REPORT_PERCENTILES},
        max_abs=int(np.flatnonzero(abs_all)[-1]),
        clipped_y16=float((hist_all[0] + hist_all[-1]) / n_all),
        folds=tuple(shifts),
        seconds=time.monotonic() - began,
    )


def _pname(q: Fraction) -> str:
    return f"p{float(q):g}"


def _save_npy(path: Path, array: np.ndarray) -> None:
    """Write an .npy atomically: a crash never leaves a truncated cache file."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".npy.tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            np.save(fh, array, allow_pickle=False)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _write_manifest(
    path: Path,
    case: str,
    coeffs: np.ndarray,
    fmt: FilterFormat,
    files: Sequence[dict],
    cfg: Config,
) -> None:
    data = {
        "version": MANIFEST_VERSION,
        "case": case,
        **provenance(cfg),
        "coeffs": np.asarray(coeffs).tolist(),
        "format": asdict(fmt),
        "notch_hz": cfg.filter.notch_hz,
        "layout": "int16 (channels, samples), y16 of N4, filter reset at every file start",
        "files": list(files),
    }
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".manifest.", suffix=".json.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=1)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# --------------------------------------------------------------------------------- run


def run_filter_golden(
    cfg: Config,
    cases: Sequence[str] | None = None,
    *,
    jobs: int = 4,
    report_path: Path = DEFAULT_REPORT,
) -> dict[str, Any]:
    """Phase 3 end to end; returns the results written to ``<results>/filter``.

    Raises :class:`FilterError` if a case fails. The SNR verdict is in the results
    (``snr.passed``); the CLI turns a failure into exit status 1.
    """
    processed = Path(cfg.paths.processed)
    try:
        included = json.loads((processed / "cases.json").read_text(encoding="utf-8"))["included"]
    except (OSError, KeyError, ValueError) as exc:
        raise FilterError(
            f"cannot read the included cases from {processed / 'cases.json'} ({exc}); "
            "run `seizure build-data` (make data) first"
        ) from exc
    selected = list(included) if cases is None else sorted(cases)
    outside = sorted(set(selected) - set(included))
    if outside:
        raise FilterError(f"case(s) {outside} are not included; included: {included}")
    if not selected:
        raise FilterError("no included cases to filter")

    fmt = FilterFormat.from_config(cfg)
    sets = _coefficient_sets(cfg, fmt)
    coeffs = sets[float(cfg.filter.notch_hz)]["coeffs_array"]
    snr = _snr_checks(cfg, sets, fmt)
    runs = _run_all(selected, cfg, coeffs, jobs)
    response = response_table(sets[float(cfg.filter.notch_hz)], cfg, fmt)
    results = {
        **provenance(cfg),
        "note": "Research demonstrator, not a medical device.",
        "filter": {
            "notch_hz": cfg.filter.notch_hz,
            "notch_q": cfg.filter.notch_q,
            "bandpass_hz": list(cfg.filter.bandpass_hz),
            "bandpass_order": cfg.filter.bandpass_order,
            "fs": cfg.data.fs,
            "coef_frac_bits": fmt.coef_frac,
            "state_frac_bits": fmt.state_frac,
            "state_bits": fmt.state_bits,
            "state_limit_bits": fmt.state_limit.bit_length() - 1,
            "settle_s": cfg.filter.settle_s,
        },
        "coefficients": {
            f"{hz:g}": {k: v for k, v in s.items() if k != "coeffs_array"} for hz, s in sets.items()
        },
        "state_bound": state_bound(coeffs, fmt),
        "response": response,
        "snr": snr,
        "input_shift": {
            "mode": cfg.quant.input_shift,
            "percentile": float(INPUT_SHIFT_PERCENTILE),
            "on": "samples covered by the fold's training windows (validation excluded)",
        },
        "cases": {run.case: _case_dict(run) for run in runs},
    }
    results_path = Path(cfg.paths.results) / RESULTS_FILE
    write_results(results_path, results)
    main = sets[float(cfg.filter.notch_hz)]
    figure = Path(report_path).parent / FIGURE_FILE
    write_response_figure(
        figure,
        np.asarray(main["sos_float"]),
        coeffs,
        cfg.data.fs,
        cfg.filter.bandpass_hz,
        notch_hz=float(cfg.filter.notch_hz),
    )
    write_report(Path(report_path), render_filter_report(results, str(results_path), FIGURE_FILE))
    return results


def _coefficient_sets(cfg: Config, fmt: FilterFormat) -> dict[float, dict[str, Any]]:
    """Design, quantise and save the configured notch's set and the 50 Hz set (Task 3.1)."""
    interim = Path(cfg.paths.interim)
    sets = {}
    for hz in sorted({float(cfg.filter.notch_hz), 50.0, 60.0}, reverse=True):
        sos = design_sos(cfg, notch_hz=hz)
        q = quantize_sos(sos, fmt.coef_frac)
        path = coeffs_path(interim, hz)
        meta = {
            "notch_hz": hz,
            "notch_q": cfg.filter.notch_q,
            "bandpass_hz": list(cfg.filter.bandpass_hz),
            "bandpass_order": cfg.filter.bandpass_order,
            "fs": cfg.data.fs,
            **provenance(cfg),
        }
        save_coeffs(path, q, sos, frac_bits=fmt.coef_frac, meta=meta)
        if not np.array_equal(load_coeffs(path), q):
            raise FilterError(f"{path}: the saved coefficients do not read back")
        sets[hz] = {
            "path": str(path),
            "coeffs": q.tolist(),
            "coeffs_array": q,
            "sos_float": sos.tolist(),
            "pole_radii": pole_radii(q, fmt.coef_frac).tolist(),
        }
    return sets


def _snr_checks(cfg: Config, sets: dict, fmt: FilterFormat) -> dict[str, Any]:
    """Task 3.3's SNR for each coefficient set, on hum at its own notch frequency."""
    out: dict[str, Any] = {
        "seconds": SNR_SECONDS,
        "skip_s": SNR_SKIP_S,
        "min_db": SNR_MIN_DB,
        "seed": cfg.seed,
    }
    for hz, s in sets.items():
        x16 = synthetic_eeg(SNR_SECONDS, cfg.data.fs, np.random.default_rng(cfg.seed), hum_hz=hz)
        sos = np.asarray(s["sos_float"])
        out[f"{hz:g}"] = snr_db(x16, s["coeffs_array"], sos, cfg.data.fs, fmt=fmt)
    out["snr_db"] = out[f"{float(cfg.filter.notch_hz):g}"]
    out["passed"] = bool(out["snr_db"] >= SNR_MIN_DB)
    return out


def _run_all(
    cases: Sequence[str], cfg: Config, coeffs: np.ndarray, jobs: int
) -> list[CaseFilterRun]:
    done: dict[str, CaseFilterRun] = {}
    failures: list[str] = []
    log.info("filtering %d case(s) with %d worker(s)", len(cases), jobs)
    if jobs <= 1:
        for case in cases:
            try:
                done[case] = filter_case(case, cfg, coeffs)
                _log_run(done[case])
            except Exception as exc:  # report every failing case, then stop
                failures.append(f"{case}: {type(exc).__name__}: {exc}")
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = {pool.submit(filter_case, case, cfg, coeffs): case for case in cases}
            for future in as_completed(futures):
                case = futures[future]
                try:
                    done[case] = future.result()
                    _log_run(done[case])
                except Exception as exc:  # report every failing case, then stop
                    failures.append(f"{case}: {type(exc).__name__}: {exc}")
    if failures:
        raise FilterError(f"{len(failures)} case(s) failed:\n  " + "\n  ".join(failures))
    return [done[case] for case in cases]


def _log_run(run: CaseFilterRun) -> None:
    shifts = sorted({f.input_shift for f in run.folds})
    log.info(
        "%s: %d files, %.1f h filtered in %.0f s; |y16| p99.9 %.0f; shifts %s",
        run.case,
        run.files,
        run.hours,
        run.seconds,
        run.abs_percentiles["p99.9"],
        shifts,
    )


def _case_dict(run: CaseFilterRun) -> dict[str, Any]:
    d = asdict(run)
    d["folds"] = [asdict(f) for f in run.folds]
    return d
