"""Event scoring of alarms on a test stream (SPEC.md, Task 2.2, R4).

- An alarm at ``t_a`` is correct for a seizure whose onset lies in
  ``[t_a + sph, t_a + sph + sop]``. A scored seizure (leading and scorable) is predicted
  if any alarm is correct for it.
- A false alarm is an alarm raised at an interictal window whose prediction window holds
  no seizure onset of any kind (:func:`seizure.eval.alarms.onset_ahead`). With the
  default config the onset clause never applies, because interictal windows lie 4 h
  from every seizure and the prediction window reaches only 30 min ahead.
- FPR/h is false alarms per interictal hour; interictal time is the stream's interictal
  windows times the hop, as in the Phase 1 report.
- Test time is the time the stream's windows stand for: window i stands for
  ``[t_start, t_start + hop)``, which is the window itself at the default 2 s hop.
  Recording gaps are not test time.
- Time in warning ρ is the share of test time inside the union of
  ``[t_a, t_a + sph + sop]`` over all alarms. A warning that runs into a recording gap or
  past the end of the stream counts only where it overlaps test time.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from seizure.eval.alarms import INTERICTAL, interictal_hours, onset_ahead

__all__ = ["EventResult", "predicted_onsets", "score_events", "stream_time", "warning_seconds"]


@dataclass(frozen=True)
class EventResult:
    """Task 2.2's event-level result for one test stream."""

    n_seizures: int
    n_predicted: int
    false_alarms: int
    interictal_h: float
    test_h: float
    tiw: float  # time in warning, a share of test time
    alarm_times: tuple[float, ...]

    @property
    def sensitivity(self) -> float:
        return self.n_predicted / self.n_seizures if self.n_seizures else math.nan

    @property
    def fpr_per_h(self) -> float:
        return self.false_alarms / self.interictal_h if self.interictal_h > 0 else math.nan

    @property
    def warning_h(self) -> float:
        return self.tiw * self.test_h


def predicted_onsets(
    alarm_times: np.ndarray, onsets: Sequence[float] | np.ndarray, sph_s: float, sop_s: float
) -> np.ndarray:
    """For each onset, whether some alarm at ``t_a`` has it in ``[t_a + sph, t_a + sph + sop]``."""
    alarms = np.asarray(alarm_times, dtype=np.float64)[None, :]
    onsets = np.asarray(onsets, dtype=np.float64)[:, None]
    return np.any((alarms + sph_s <= onsets) & (onsets <= alarms + sph_s + sop_s), axis=1)


def stream_time(stream: np.ndarray, hop_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Test time of a stream as disjoint intervals in time order: the union of
    ``[t_start, t_start + hop)`` over its windows."""
    starts = np.asarray(stream["t_start"], dtype=np.float64)
    return _union(starts, starts + hop_s)


def warning_seconds(
    alarm_times: np.ndarray, horizon_s: float, starts: np.ndarray, ends: np.ndarray
) -> float:
    """Seconds of ``[starts, ends)`` covered by the union of ``[t_a, t_a + horizon_s]``.

    ``starts`` and ``ends`` describe the test time as intervals in time order; they may
    touch or overlap.
    """
    alarms = np.sort(np.asarray(alarm_times, dtype=np.float64))
    w_start, w_end = _union(alarms, alarms + horizon_s)
    c_start, c_end = _union(np.asarray(starts, np.float64), np.asarray(ends, np.float64))
    if w_start.size == 0 or c_start.size == 0:
        return 0.0
    covered = _measure_before(w_start, w_end, c_end) - _measure_before(w_start, w_end, c_start)
    return float(np.sum(covered))


def score_events(
    alarm_times: np.ndarray,
    stream: np.ndarray,
    *,
    scored_onsets: Sequence[float] | np.ndarray,
    all_onsets: Sequence[float] | np.ndarray,
    sph_s: float,
    sop_s: float,
    hop_s: float,
) -> EventResult:
    """Score the alarms of one test stream.

    ``stream`` holds the test windows in time order (rows of ``eval_stream``, with
    ``t_start``, ``t_end`` and ``label``); every alarm time must be the end time of one of
    them. ``scored_onsets`` are the onsets of the leading, scorable seizures scored on
    this stream; ``all_onsets`` are every seizure onset of the case, which can excuse an
    alarm from being false.
    """
    alarms = np.asarray(alarm_times, dtype=np.float64)
    t_end = stream["t_end"]
    rows = np.searchsorted(t_end, alarms)
    inside = rows < t_end.size
    if not np.all(inside) or not np.array_equal(t_end[rows], alarms):
        raise ValueError("every alarm time must be the end time of a window of the stream")
    interictal = stream["label"][rows] == INTERICTAL
    false = interictal & ~onset_ahead(alarms, all_onsets, sph_s, sop_s)
    c_start, c_end = stream_time(stream, hop_s)
    test_s = float(np.sum(c_end - c_start))
    warned = warning_seconds(alarms, sph_s + sop_s, c_start, c_end)
    return EventResult(
        n_seizures=len(scored_onsets),
        n_predicted=int(np.count_nonzero(predicted_onsets(alarms, scored_onsets, sph_s, sop_s))),
        false_alarms=int(np.count_nonzero(false)),
        interictal_h=interictal_hours(stream["label"], hop_s),
        test_h=test_s / 3600.0,
        tiw=warned / test_s if test_s > 0 else 0.0,
        alarm_times=tuple(float(t) for t in alarms),
    )


def _union(starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Disjoint intervals covering the union of ``[starts, ends)``, given sorted starts."""
    if starts.size == 0:
        return starts, ends
    if np.any(np.diff(starts) < 0):
        raise ValueError("interval starts must be in time order")
    reach = np.maximum.accumulate(ends)
    new = np.ones(starts.size, dtype=bool)
    new[1:] = starts[1:] > reach[:-1]  # a gap before this interval
    first = np.flatnonzero(new)
    last = np.append(first[1:] - 1, starts.size - 1)
    return starts[first], reach[last]


def _measure_before(starts: np.ndarray, ends: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Seconds of the disjoint sorted intervals ``[starts, ends)`` that lie before each ``t``."""
    lengths = np.concatenate(([0.0], np.cumsum(ends - starts)))
    done = np.searchsorted(ends, t, side="right")  # intervals that end by t
    current = np.minimum(done, starts.size - 1)
    partial = np.where(done < starts.size, np.clip(t - starts[current], 0.0, None), 0.0)
    return lengths[done] + partial
