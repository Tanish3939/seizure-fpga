"""``seizure vectors`` (``make vectors``): the golden test vector sets (SPEC.md, Task 5.7).

Every set is written by :func:`seizure.golden.vectors.write_set` to ``<paths.vectors>/<set>/``:

- **Patient sets**, named after the case, one per representative patient of the chosen
  run: the patients with the highest, the median and the lowest mean validation AUC,
  each with its median fold (the rule of D48, validation numbers only). A set holds that
  fold's profile and 100 consecutive windows of its test block: raw samples from the raw
  cache, back to back, the filter reset on the first window. The 100 windows are the
  unbroken run within one segment that holds the most preictal windows; a tie goes to
  the latest (decision D59).
- **Edge sets**, on the first patient set's profile, :data:`EDGE_WINDOWS` windows each:
  ``zeros`` (all-zero input), ``square`` (full-scale square waves), ``noise`` (uniform
  int16 noise), ``impulse`` (one full-scale sample per window), ``reset`` (the
  synthetic EEG-like signal with a second filter reset in the middle) and ``bypass``
  (filtered windows, then two ``BYPASS_FILTER`` windows of int16 noise, then filtered
  windows again, which continue from the state before the bypass).
- **sample**: the first patient set's profile and 4 windows of the synthetic EEG-like
  signal of Task 3.3, the filter reset on the first. It is committed under
  ``vectors/sample/`` so CI and the HLS testbench run without the dataset; its input is
  synthetic so that no recording enters git (R14).

All randomness comes from the config seed (R12), and no file records a time, so a re-run
writes the same bytes. ``<results>/vectors.json`` records the provenance, every set's
meta.json and one SHA-256 over every file (:func:`seizure.golden.vectors.digest`).
"""

from __future__ import annotations

import json
import logging
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from seizure.config import Config, hash_matches
from seizure.data.build import provenance
from seizure.data.filter_report import synthetic_eeg
from seizure.data.labels import PREICTAL
from seizure.data.splits import rows_from_ranges
from seizure.eval.alarms import stream_breaks
from seizure.eval.report import write_results
from seizure.golden.blob import BlobError, Profile, ProfileError, unpack
from seizure.golden.vectors import FLAG_BYPASS_FILTER, FLAG_RESET_FILTER, digest, write_set
from seizure.train.dataset import CaseData
from seizure.train.fp32_report import ReportError, Run, representative
from seizure.train.train_fp32 import run_dir as fp32_run_dir
from seizure.train.train_qat import profile_path

__all__ = [
    "EDGE_SETS",
    "EDGE_WINDOWS",
    "PATIENT_WINDOWS",
    "SAMPLE_SET",
    "SAMPLE_WINDOWS",
    "PatientSpan",
    "VectorsError",
    "choose_span",
    "edge_inputs",
    "run_vectors",
]

log = logging.getLogger(__name__)

#: Task 5.7: three patients with 100 consecutive test windows each.
PATIENT_WINDOWS = 100
#: Task 5.7: the committed sample set holds 1 profile and 4 windows.
SAMPLE_WINDOWS = 4
SAMPLE_SET = "sample"
#: Windows per edge set (decision D59).
EDGE_WINDOWS = 8
EDGE_SETS = ("zeros", "square", "noise", "impulse", "reset", "bypass")
#: Key of the vectors' random streams; other phases use 2 to 5.
_VECTOR_KEY = 6
_INT16_MIN, _INT16_MAX = -32768, 32767


class VectorsError(RuntimeError):
    """``seizure vectors`` cannot run."""


@dataclass(frozen=True)
class PatientSpan:
    """The windows of one patient set."""

    role: str  # "highest", "median" or "lowest" mean validation AUC (D48)
    case: str
    fold: str
    test_block: int
    rows: np.ndarray  # eval-stream rows, consecutive
    preictal: int  # how many of them are preictal


# --------------------------------------------------------------------------- choices


def representative_folds(cfg: Config) -> list[tuple[str, str, str]]:
    """``(role, case, fold)`` of the chosen run's representative patients (D48)."""
    path = fp32_run_dir(cfg) / "results.json"
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise VectorsError(f"no FP32 results at {path} ({exc}); run `make train` first") from exc
    if not hash_matches(results.get("config_sha256"), cfg):
        raise VectorsError(f"{path} was written with another config")
    run = Run("", "", cfg, path, results)
    try:
        return [(p.role, p.case, p.fold) for p in representative(run)]
    except (OSError, ReportError) as exc:
        raise VectorsError(f"cannot pick the representative patients: {exc}") from exc


def choose_span(
    labels: np.ndarray, breaks: np.ndarray, n: int = PATIENT_WINDOWS
) -> tuple[int, int]:
    """Start (a position in the sub-stream) and preictal count of the ``n`` consecutive
    windows without a break inside that hold the most preictal windows; ties go to the
    latest start. ``breaks[i]`` marks where a run starts (:func:`stream_breaks`)."""
    labels = np.asarray(labels)
    breaks = np.asarray(breaks, dtype=bool)
    if labels.shape != breaks.shape or labels.ndim != 1:
        raise ValueError("labels and breaks must be equal 1-D shapes")
    if labels.size < n:
        raise VectorsError(f"the test block holds {labels.size} windows, fewer than {n}")
    pre = np.concatenate([[0], np.cumsum(labels == PREICTAL)])
    inner = np.concatenate([[0], np.cumsum(breaks)])
    starts = np.arange(labels.size - n + 1)
    # A span may begin at a break but must not contain one after its first window.
    ok = inner[starts + n] - inner[starts + 1] == 0
    if not ok.any():
        raise VectorsError(f"no {n} consecutive windows without a break")
    count = np.where(ok, pre[starts + n] - pre[starts], -1)
    best = int(count.max())
    start = int(np.flatnonzero(count == best)[-1])
    return start, best


def patient_span(cfg: Config, data: CaseData, role: str, fold_name: str) -> PatientSpan:
    fold = data.fold(fold_name)
    stream = data.eval_stream
    rows = rows_from_ranges(fold.test_stream_rows)
    breaks = stream_breaks(rows, stream["segment_break"])
    start, preictal = choose_span(stream["label"][rows], breaks)
    return PatientSpan(
        role, data.case, fold_name, fold.test_block, rows[start : start + PATIENT_WINDOWS], preictal
    )


def raw_windows(cfg: Config, data: CaseData, rows: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Raw int16 samples ``(windows, channels, samples)`` of consecutive stream rows in one
    segment, read from the raw cache, and where they come from."""
    stream = data.eval_stream[rows]
    width = cfg.data.window_samples
    seg = np.unique(stream["seg_idx"])
    starts = stream["start_sample"].astype(np.int64)
    if seg.size != 1 or np.any(np.diff(starts) != width):
        raise VectorsError(f"{data.case}: rows {rows[0]}-{rows[-1]} are not back to back")
    seg_idx = int(seg[0])
    segment = data.timeline.segments[seg_idx]
    path = data.timeline.cache_path(Path(cfg.paths.interim) / data.case / "raw", seg_idx)
    try:
        raw = np.load(path, mmap_mode="r", allow_pickle=False)
    except OSError as exc:
        raise VectorsError(f"{data.case}: no raw cache {path} ({exc})") from exc
    a, b = int(starts[0]), int(starts[-1]) + width
    if raw.dtype != np.int16 or raw.shape[0] != len(data.timeline.channels) or b > raw.shape[1]:
        raise VectorsError(f"{path}: {raw.dtype} {raw.shape} does not hold samples {a}-{b}")
    block = np.array(raw[:, a:b])
    windows = block.reshape(block.shape[0], rows.size, width).transpose(1, 0, 2)
    source = {
        "file": segment.file,
        "start_sample": a,
        "end_sample": b,
        "start_s_in_file": a / cfg.data.fs,
        "stream_rows": [int(rows[0]), int(rows[-1]) + 1],
        "labels": {
            "preictal": int(np.count_nonzero(stream["label"] == PREICTAL)),
            "interictal": int(np.count_nonzero(stream["label"] == 0)),
            "unlabelled": int(np.count_nonzero(stream["label"] < 0)),
        },
    }
    return np.ascontiguousarray(windows), source


def load_profile(cfg: Config, case: str, index: int) -> Profile:
    path = profile_path(cfg, case, index)
    try:
        return unpack(path.read_bytes())
    except (OSError, BlobError, ProfileError) as exc:
        raise VectorsError(
            f"no valid profile at {path} ({exc}); run `seizure quant` (make quant) first"
        ) from exc


# ------------------------------------------------------------------------- edge sets


def _rng(cfg: Config, name: str) -> np.random.Generator:
    return np.random.default_rng([cfg.seed, _VECTOR_KEY, zlib.crc32(name.encode("utf-8"))])


def synthetic_windows(cfg: Config, name: str, n_windows: int, n_ch: int) -> np.ndarray:
    """The Task 3.3 EEG-like signal, one independent stream per channel, as windows."""
    width = cfg.data.window_samples
    rng = _rng(cfg, name)
    seconds = n_windows * width / cfg.data.fs
    channels = [synthetic_eeg(seconds, cfg.data.fs, rng, cfg.filter.notch_hz) for _ in range(n_ch)]
    signal = np.stack(channels)[:, : n_windows * width]
    return np.ascontiguousarray(signal.reshape(n_ch, n_windows, width).transpose(1, 0, 2))


def edge_inputs(cfg: Config, name: str, n_ch: int) -> tuple[np.ndarray, np.ndarray, str]:
    """Samples, flags and a description of one edge set (D59)."""
    n, width = EDGE_WINDOWS, cfg.data.window_samples
    flags = np.zeros(n, dtype=np.int64)
    flags[0] = FLAG_RESET_FILTER
    t = np.arange(n * width)
    if name == "zeros":
        x = np.zeros((n, n_ch, width), dtype=np.int16)
        text = "all-zero input"
    elif name == "square":
        signal = np.empty((n_ch, n * width), dtype=np.int16)
        for c in range(n_ch):
            half = 2 ** (3 + c % 4)  # periods of 16 to 128 samples: 16 Hz down to 2 Hz
            high = ((t + 3 * c) // half) % 2 == 0
            signal[c] = np.where(high, _INT16_MAX, _INT16_MIN)
        x = signal.reshape(n_ch, n, width).transpose(1, 0, 2)
        text = "full-scale square waves, half-periods of 8 to 64 samples by channel"
    elif name == "noise":
        x = _rng(cfg, name).integers(_INT16_MIN, _INT16_MAX + 1, (n, n_ch, width)).astype(np.int16)
        text = "uniform random int16 noise over the full range"
    elif name == "impulse":
        x = np.zeros((n, n_ch, width), dtype=np.int16)
        for w in range(n):
            x[w, w % n_ch, (61 * w + 17) % width] = _INT16_MAX if w % 2 == 0 else _INT16_MIN
        text = (
            "one full-scale impulse per window, alternating sign; the filter rings across windows"
        )
    elif name == "reset":
        x = synthetic_windows(cfg, name, n, n_ch)
        flags[n // 2] = FLAG_RESET_FILTER
        text = f"synthetic EEG-like signal, filter reset on windows 0 and {n // 2}"
    elif name == "bypass":
        x = synthetic_windows(cfg, name, n, n_ch)
        lo, hi = n // 2, n // 2 + 2
        x[lo:hi] = _rng(cfg, name + "/y16").integers(
            _INT16_MIN, _INT16_MAX + 1, (hi - lo, n_ch, width)
        )
        flags[lo:hi] |= FLAG_BYPASS_FILTER
        text = (
            f"synthetic EEG-like signal; windows {lo} and {hi - 1} bypass the filter with int16 "
            "noise as y16, and the filter resumes afterwards from the state it had before"
        )
    else:
        raise ValueError(f"unknown edge set {name!r}; known: {EDGE_SETS}")
    return np.ascontiguousarray(x, dtype=np.int16), flags, text


# --------------------------------------------------------------------------- the run


def run_vectors(cfg: Config, out_dir: Path | None = None) -> dict[str, Any]:
    """Write every vector set and ``<results>/vectors.json``; return that record."""
    root = Path(cfg.paths.vectors if out_dir is None else out_dir)
    picks = representative_folds(cfg)
    metas: list[dict[str, Any]] = []
    first: Profile | None = None
    for role, case, fold_name in picks:
        data = CaseData(case, cfg)
        span = patient_span(cfg, data, role, fold_name)
        profile = load_profile(cfg, case, span.test_block)
        samples, source = raw_windows(cfg, data, span.rows)
        flags = np.zeros(PATIENT_WINDOWS, dtype=np.int64)
        flags[0] = FLAG_RESET_FILTER
        text = (
            f"{case} ({role} mean validation AUC, D48), fold {fold_name}: {PATIENT_WINDOWS} "
            f"consecutive test windows of raw samples, {span.preictal} of them preictal"
        )
        meta = write_set(
            root / case,
            profile,
            samples,
            flags,
            description=text,
            source={
                "kind": "patient",
                "role": role,
                "case": case,
                "fold": fold_name,
                "test_block": span.test_block,
                **source,
            },
        )
        metas.append(meta)
        log.info(
            "%s: %d windows, %d preictal, profile %d",
            case,
            PATIENT_WINDOWS,
            span.preictal,
            profile.profile_id,
        )
        if first is None:
            first = profile
    assert first is not None
    base = {
        "kind": "edge",
        "profile_from": metas[0]["source"]["case"],
        "profile_fold": metas[0]["source"]["fold"],
    }
    for name in EDGE_SETS:
        samples, flags, text = edge_inputs(cfg, name, first.n_channels)
        metas.append(write_set(root / name, first, samples, flags, description=text, source=base))
    samples = synthetic_windows(cfg, SAMPLE_SET, SAMPLE_WINDOWS, first.n_channels)
    flags = np.zeros(SAMPLE_WINDOWS, dtype=np.int64)
    flags[0] = FLAG_RESET_FILTER
    metas.append(
        write_set(
            root / SAMPLE_SET,
            first,
            samples,
            flags,
            description=f"{SAMPLE_WINDOWS} windows of the synthetic EEG-like signal (Task 3.3), "
            "filter reset on the first; committed for CI and the HLS testbench",
            source={**base, "kind": "sample"},
        )
    )
    record = {
        **provenance(cfg),
        "vectors_dir": str(root),
        "digest_sha256": digest(metas),
        "sets": metas,
    }
    write_results(Path(cfg.paths.results) / "vectors.json", record)
    return record


def set_names(cfg: Config) -> Sequence[str]:
    """The names of every set :func:`run_vectors` writes, patient sets first."""
    return [case for _, case, _ in representative_folds(cfg)] + [*EDGE_SETS, SAMPLE_SET]
