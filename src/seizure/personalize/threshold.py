"""Alarm thresholds from an unlabelled calibration stream (SPEC.md, Task 6.2).

Stage A knows nothing of the patient's seizures, so every alarm on its calibration stream
counts against the target rate ``alarms.target_fpr_per_h``.
:func:`threshold_from_calibration` smooths the scores as the alarm harness does (Task
2.1), then:

- when the stream is long enough to observe the target, that is when
  ``target × hours`` allows at least one alarm, it tries the candidates of Task 2.1
  (every 0.5th percentile of the smoothed scores) from the lowest up and keeps the first
  whose alarms, with the refractory period, number at most ``target × hours``;
- otherwise (one hour at 0.15 alarms per hour allows none) it takes the quantile of the
  smoothed scores that matches the target: a threshold exceeded by a share
  ``target × hop_s / 3600`` of the windows, that is by ``target`` windows per hour. The
  choice is logged.

NumPy and the alarm harness only.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

import numpy as np

from seizure.eval.alarms import PERCENTILE_STEP, alarm_rows, smooth

__all__ = ["CalibrationThreshold", "threshold_from_calibration"]

log = logging.getLogger(__name__)

#: Slack when comparing an alarm count with ``target × hours`` (as in the alarm harness).
_COUNT_SLACK = 1e-9


@dataclass(frozen=True)
class CalibrationThreshold:
    """The threshold :func:`threshold_from_calibration` chose, and how."""

    threshold: float
    method: str  # "alarms": the lowest candidate meeting the target; "quantile": too short
    hours: float  # length of the calibration stream: windows × hop
    allowed_alarms: float  # target × hours
    alarms: int  # alarms on the calibration stream at this threshold
    quantile: float | None  # the quantile taken, for method "quantile"
    n_candidates: int  # candidates tried by method "alarms"; 0 for "quantile"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def threshold_from_calibration(
    scores: np.ndarray,
    target_fpr_per_h: float,
    refractory_s: float,
    *,
    t_end: np.ndarray,
    breaks: np.ndarray,
    smooth_windows: int,
    hop_s: float,
) -> CalibrationThreshold:
    """The alarm threshold of an unlabelled calibration stream.

    ``scores`` are the raw window scores of the stream in time order, ``t_end`` the
    windows' end times, ``breaks`` where smoothing restarts and ``hop_s`` the time one
    window stands for. Alarms follow the harness: the smoothed score above the threshold,
    at most one per ``refractory_s``.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError(f"expected a non-empty 1-D stream of scores, got shape {scores.shape}")
    if not target_fpr_per_h > 0 or not hop_s > 0:
        raise ValueError("the target rate and the hop must be positive")
    smoothed = smooth(scores, breaks, smooth_windows)
    t_end = np.asarray(t_end, dtype=np.float64)
    hours = scores.size * hop_s / 3600.0
    allowed = target_fpr_per_h * hours
    if allowed < 1.0:
        q = float(min(max(1.0 - target_fpr_per_h * hop_s / 3600.0, 0.0), 1.0))
        threshold = float(np.quantile(smoothed, q))
        alarms = int(alarm_rows(t_end, smoothed, threshold, refractory_s).size)
        log.info(
            "calibration stream of %.2f h: at %g alarms/h the target allows %.2f alarms, "
            "fewer than one, so the threshold is the %.6f quantile of the smoothed scores "
            "(%g; %d alarm(s) on the stream)",
            hours,
            target_fpr_per_h,
            allowed,
            q,
            threshold,
            alarms,
        )
        return CalibrationThreshold(threshold, "quantile", hours, allowed, alarms, q, 0)
    percentiles = np.arange(0.0, 100.0 + PERCENTILE_STEP / 2, PERCENTILE_STEP)
    candidates = np.unique(np.percentile(smoothed, percentiles))
    for threshold in candidates:
        alarms = int(alarm_rows(t_end, smoothed, float(threshold), refractory_s).size)
        if alarms <= allowed + _COUNT_SLACK:
            return CalibrationThreshold(
                float(threshold), "alarms", hours, allowed, alarms, None, int(candidates.size)
            )
    # The largest candidate is the largest smoothed score, and no score lies above it.
    raise AssertionError("no candidate threshold met the target; this cannot happen")
