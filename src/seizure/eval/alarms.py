"""Alarm logic: smoothing, alarms and the threshold choice (SPEC.md, Task 2.1).

Scores come one per window of an evaluation stream: rows of ``eval_stream``
(:mod:`seizure.data.windows`) in time order, one window every ``data.eval_hop_s``.

1. :func:`smooth` takes a causal moving mean over the last ``alarms.smooth_windows``
   windows. It restarts at every break: the first window of a segment and, in a
   sub-stream, every place where its rows jump (:func:`stream_breaks`).
2. :func:`raise_alarms` raises an alarm at a window's end time when the smoothed score is
   above the threshold and at least the refractory period ``(sph + sop) × 60`` s has
   passed since the previous alarm.
3. :func:`choose_threshold` picks the lowest candidate threshold, among every 0.5th
   percentile of the smoothed scores, whose false alarms per interictal hour on a
   validation stream are at most ``alarms.target_fpr_per_h``.

A false alarm is an alarm raised at an interictal window whose prediction window
``[t_a + sph, t_a + sph + sop]`` holds no seizure onset (Task 2.2). Interictal time is
the number of interictal windows times ``data.eval_hop_s``, as in the Phase 1 report.

This module imports only the standard library and NumPy, so Phase 9 can copy it to the
board unchanged (Task 9.4); ``tests/test_import_rules.py`` holds it to that.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "INTERICTAL",
    "MIN_VAL_INTERICTAL_H",
    "PERCENTILE_STEP",
    "ThresholdChoice",
    "alarm_rows",
    "choose_threshold",
    "interictal_hours",
    "onset_ahead",
    "raise_alarms",
    "search_threshold",
    "smooth",
    "stream_breaks",
]

#: The interictal window label of :mod:`seizure.data.labels`, repeated here so that this
#: module stays NumPy-only. A test checks that the two agree.
INTERICTAL = 0

#: Task 2.1: candidate thresholds sit at every 0.5th percentile of the smoothed scores.
PERCENTILE_STEP = 0.5

#: Task 2.1: with less validation interictal time than this, the threshold is chosen on
#: the training fold's interictal scores instead (:func:`seizure.eval.metrics.evaluate_fold`).
MIN_VAL_INTERICTAL_H = 1.0

#: Slack when comparing a false-alarm count with ``target × hours``, so that a count that
#: meets the target exactly is not refused because of rounding in ``hours``.
_COUNT_SLACK = 1e-9


@dataclass(frozen=True)
class ThresholdChoice:
    """The result of :func:`search_threshold`."""

    threshold: float
    false_alarms: int  # on the stream searched, at this threshold
    interictal_h: float  # interictal hours of that stream
    n_candidates: int  # distinct candidate thresholds

    @property
    def fpr_per_h(self) -> float:
        return self.false_alarms / self.interictal_h


def smooth(scores: np.ndarray, segment_break: np.ndarray, n: int) -> np.ndarray:
    """Causal moving mean over the last ``n`` windows, restarting at every break.

    ``segment_break[i]`` is True where a new run starts; the first window always starts
    one. Window i averages the windows from ``max(i - n + 1, start of its run)`` to i,
    so right after a break it averages whatever windows are available.
    """
    scores = np.asarray(scores, dtype=np.float64)
    breaks = np.asarray(segment_break, dtype=bool)
    if scores.ndim != 1 or breaks.shape != scores.shape:
        raise ValueError(
            f"scores {scores.shape} and segment_break {breaks.shape} must be equal 1-D shapes"
        )
    if n < 1:
        raise ValueError(f"the smoothing length must be at least 1, got {n}")
    if not np.all(np.isfinite(scores)):
        raise ValueError("scores must be finite")
    index = np.arange(scores.size)
    run_start = np.maximum.accumulate(np.where(breaks, index, 0))
    count = np.minimum(index - run_start + 1, n)  # windows averaged: n, fewer after a break
    # Sum each window's values directly rather than differencing a running total, whose
    # rounding error grows along the stream.
    total = scores.copy()
    for lag in range(1, min(n, scores.size)):
        total[lag:] += np.where(count[lag:] > lag, scores[:-lag], 0.0)
    return total / count


def stream_breaks(rows: np.ndarray, segment_break: np.ndarray) -> np.ndarray:
    """Where smoothing restarts in the sub-stream ``eval_stream[rows]``.

    ``segment_break`` is the flag of the whole stream. A sub-stream restarts at its first
    window, at every window that starts a segment, and wherever its rows jump.
    """
    rows = np.asarray(rows, dtype=np.int64)
    breaks = np.asarray(segment_break, dtype=bool)[rows]
    if rows.size:
        breaks[0] = True
        breaks[1:] |= np.diff(rows) != 1
    return breaks


def raise_alarms(
    t_end: np.ndarray, smoothed: np.ndarray, thr: float, refractory_s: float
) -> np.ndarray:
    """Alarm times: the end time of each window whose smoothed score is above ``thr``,
    once at least ``refractory_s`` has passed since the previous alarm."""
    t_end = np.asarray(t_end, dtype=np.float64)
    return t_end[alarm_rows(t_end, smoothed, thr, refractory_s)]


def alarm_rows(
    t_end: np.ndarray, smoothed: np.ndarray, thr: float, refractory_s: float
) -> np.ndarray:
    """Positions in the stream of the windows that raise :func:`raise_alarms`' alarms."""
    t_end, smoothed = _check_stream(t_end, smoothed)
    if not refractory_s >= 0:
        raise ValueError(f"the refractory period must be at least 0 s, got {refractory_s}")
    return _alarm_rows(t_end, smoothed, thr, refractory_s)


def onset_ahead(
    alarm_times: np.ndarray, onsets: Sequence[float] | np.ndarray, sph_s: float, sop_s: float
) -> np.ndarray:
    """For each alarm at ``t_a``: does an onset lie in ``[t_a + sph, t_a + sph + sop]``?"""
    times = np.asarray(alarm_times, dtype=np.float64)
    ordered = np.sort(np.asarray(onsets, dtype=np.float64))
    first = np.searchsorted(ordered, times + sph_s, side="left")
    past = np.searchsorted(ordered, times + sph_s + sop_s, side="right")
    return past > first


def interictal_hours(labels: np.ndarray, hop_s: float) -> float:
    """Interictal time of a stream: its interictal windows times the hop, in hours."""
    return float(np.count_nonzero(np.asarray(labels) == INTERICTAL)) * hop_s / 3600.0


def search_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    t_end: np.ndarray,
    breaks: np.ndarray,
    *,
    smooth_windows: int,
    target_fpr_per_h: float,
    refractory_s: float,
    hop_s: float,
    sph_s: float,
    sop_s: float,
    onsets: Sequence[float] | np.ndarray = (),
) -> ThresholdChoice:
    """The lowest candidate threshold with at most ``target_fpr_per_h`` false alarms per
    interictal hour on one stream.

    The stream is given window by window in time order: raw ``scores``, ``labels``,
    window end times ``t_end`` and the ``breaks`` where smoothing restarts. Candidates
    are every :data:`PERCENTILE_STEP` percentile of the smoothed scores, tried from the
    lowest up. The false-alarm count need not fall as the threshold rises (the
    refractory period can hide alarms), so the search does not bisect. ``onsets`` are
    the seizure onsets that can excuse an alarm (see the module docstring).
    """
    smoothed = smooth(scores, breaks, smooth_windows)
    t_end, smoothed = _check_stream(t_end, smoothed)
    labels = np.asarray(labels)
    if labels.shape != smoothed.shape:
        raise ValueError(f"labels {labels.shape} do not match scores {smoothed.shape}")
    hours = interictal_hours(labels, hop_s)
    if hours <= 0:
        raise ValueError("the stream has no interictal windows to choose a threshold on")
    interictal = labels == INTERICTAL
    allowed = target_fpr_per_h * hours + _COUNT_SLACK
    percentiles = np.arange(0.0, 100.0 + PERCENTILE_STEP / 2, PERCENTILE_STEP)
    candidates = np.unique(np.percentile(smoothed, percentiles))
    for thr in candidates:
        rows = _alarm_rows(t_end, smoothed, thr, refractory_s)
        false = interictal[rows] & ~onset_ahead(t_end[rows], onsets, sph_s, sop_s)
        count = int(np.count_nonzero(false))
        if count <= allowed:
            return ThresholdChoice(float(thr), count, hours, int(candidates.size))
    # The largest candidate is the largest smoothed score, and no score lies above it.
    raise AssertionError("no candidate threshold met the target; this cannot happen")


def choose_threshold(
    val_stream_scores: np.ndarray,
    val_labels: np.ndarray,
    cfg: Any,
    *,
    t_end: np.ndarray,
    segment_break: np.ndarray,
    onsets: Sequence[float] | np.ndarray = (),
) -> float:
    """Task 2.1's threshold for one validation stream, with the settings of ``cfg``.

    ``cfg`` is the project :class:`~seizure.config.Config`; this module does not import
    it, so that it stays NumPy-only. ``segment_break`` marks where smoothing restarts
    (:func:`stream_breaks` gives it for a sub-stream of ``eval_stream``). Falling back to
    training-fold interictal scores when validation holds under
    :data:`MIN_VAL_INTERICTAL_H` is the caller's job, because only the caller has them.
    """
    return search_threshold(
        val_stream_scores,
        val_labels,
        t_end,
        segment_break,
        smooth_windows=cfg.alarms.smooth_windows,
        target_fpr_per_h=cfg.alarms.target_fpr_per_h,
        refractory_s=cfg.refractory_s,
        hop_s=cfg.data.eval_hop_s,
        sph_s=cfg.labels.sph_min * 60.0,
        sop_s=cfg.labels.sop_min * 60.0,
        onsets=onsets,
    ).threshold


def _check_stream(t_end: np.ndarray, smoothed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t_end = np.asarray(t_end, dtype=np.float64)
    smoothed = np.asarray(smoothed, dtype=np.float64)
    if t_end.ndim != 1 or t_end.shape != smoothed.shape:
        raise ValueError(
            f"t_end {t_end.shape} and scores {smoothed.shape} must be equal 1-D shapes"
        )
    if np.any(np.diff(t_end) <= 0):
        raise ValueError("window end times must increase strictly")
    return t_end, smoothed


def _alarm_rows(
    t_end: np.ndarray, smoothed: np.ndarray, thr: float, refractory_s: float
) -> np.ndarray:
    """:func:`alarm_rows` without the input checks, for the threshold search."""
    above = np.flatnonzero(smoothed > thr)
    times = t_end[above]
    picked = []
    k = 0
    while k < above.size:
        picked.append(above[k])
        # The next alarm is the first window above threshold at least refractory_s later.
        k = max(k + 1, int(np.searchsorted(times, times[k] + refractory_s, side="left")))
    return np.asarray(picked, dtype=np.int64)
