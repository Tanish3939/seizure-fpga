"""Thresholds from an unlabelled calibration stream (SPEC.md, Task 6.2)."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from seizure.eval.alarms import smooth
from seizure.personalize.threshold import threshold_from_calibration

HOP = 2.0
REFRACTORY = 1800.0
TARGET = 0.15


def _stream(hours: float, bumps: list[tuple[int, int, float]], seed: int = 0):
    """Scores uniform in [0, 1) with plateaus ``(start, width, height)``; end times; breaks."""
    n = round(hours * 3600 / HOP)
    scores = np.random.default_rng(seed).uniform(0.0, 1.0, n)
    for start, width, height in bumps:
        scores[start : start + width] = height
    t_end = (np.arange(n) + 1) * HOP
    breaks = np.zeros(n, dtype=bool)
    breaks[0] = True
    return scores, t_end, breaks


def _choose(scores, t_end, breaks, smooth_windows: int = 1):
    return threshold_from_calibration(
        scores,
        TARGET,
        REFRACTORY,
        t_end=t_end,
        breaks=breaks,
        smooth_windows=smooth_windows,
        hop_s=HOP,
    )


def test_the_lowest_threshold_that_meets_the_target() -> None:
    """20 hours at 0.15 alarms per hour allow 3 alarms. Plateaus at 6, 7, 8, 9 and 10 raise
    one alarm each; above 7 three remain, above 6 four."""
    bumps = [(3600 + 7000 * i, 400, h) for i, h in enumerate((6.0, 7.0, 8.0, 9.0, 10.0))]
    got = _choose(*_stream(20.0, bumps))
    assert got.method == "alarms"
    assert got.allowed_alarms == pytest.approx(3.0)
    assert got.threshold == 7.0
    assert got.alarms == 3
    assert got.hours == pytest.approx(20.0)
    assert got.quantile is None and got.n_candidates > 5


def test_every_alarm_counts_once_per_refractory_period() -> None:
    """Three plateaus at 10 within one refractory period raise one alarm, so above 6 the
    alarms are those of 7, 8 and the cluster: three, which the target allows."""
    bumps = [(3600, 400, 6.0), (10600, 400, 7.0), (17600, 400, 8.0)]
    bumps += [(24600 + 300 * i, 100, 10.0) for i in range(3)]  # 600 s apart
    got = _choose(*_stream(20.0, bumps))
    assert (got.threshold, got.alarms) == (6.0, 3)


def test_the_scores_are_smoothed_as_the_harness_smooths_them() -> None:
    bumps = [(3600 + 7000 * i, 400, h) for i, h in enumerate((6.0, 7.0, 8.0, 9.0, 10.0))]
    scores, t_end, breaks = _stream(20.0, bumps, seed=1)
    smoothed = smooth(scores, breaks, 30)
    assert _choose(scores, t_end, breaks, smooth_windows=30) == _choose(smoothed, t_end, breaks)


def test_a_short_stream_takes_the_quantile_of_the_target_rate(caplog) -> None:
    """One hour at 0.15 alarms per hour allows less than one alarm: the threshold is the
    smoothed score that a share 0.15 × 2 s / 3600 s of the windows exceed."""
    scores, t_end, breaks = _stream(1.0, [(600, 40, 5.0)])
    with caplog.at_level(logging.INFO, logger="seizure.personalize.threshold"):
        got = _choose(scores, t_end, breaks, smooth_windows=30)
    q = 1.0 - TARGET * HOP / 3600.0
    assert got.method == "quantile"
    assert got.quantile == pytest.approx(q)
    assert got.threshold == float(np.quantile(smooth(scores, breaks, 30), q))
    assert got.allowed_alarms == pytest.approx(0.15)
    assert got.n_candidates == 0
    assert "quantile" in caplog.text and "fewer than one" in caplog.text


def test_bad_streams_are_refused() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        _choose(np.zeros(0), np.zeros(0), np.zeros(0, dtype=bool))
    scores, t_end, breaks = _stream(1.0, [])
    with pytest.raises(ValueError, match="positive"):
        threshold_from_calibration(
            scores, 0.0, REFRACTORY, t_end=t_end, breaks=breaks, smooth_windows=1, hop_s=HOP
        )
