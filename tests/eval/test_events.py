"""Tests for seizure.eval.events (Task 2.2), against a slow time-grid reference (R13)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from seizure.data.windows import EVAL_DTYPE
from seizure.eval.events import predicted_onsets, score_events, warning_seconds

SPH, SOP, HOP = 10.0, 50.0, 2.0


def make_stream(segments, labels=None, hop=HOP):
    """Eval-stream rows for segments given as (start_s, n_windows), windows of one hop."""
    starts = np.concatenate([s + hop * np.arange(n) for s, n in segments])
    stream = np.zeros(starts.size, dtype=EVAL_DTYPE)
    stream["t_start"] = starts
    stream["t_end"] = starts + hop
    stream["label"] = 0 if labels is None else labels
    return stream


def score(alarms, stream, scored=(), onsets=None, hop=HOP):
    return score_events(
        np.asarray(alarms, dtype=np.float64),
        stream,
        scored_onsets=list(scored),
        all_onsets=list(scored) if onsets is None else list(onsets),
        sph_s=SPH,
        sop_s=SOP,
        hop_s=hop,
    )


# -- slow reference ----------------------------------------------------------------------


def ref_score(alarms, stream, scored, onsets, hop):
    """Event scoring by direct loops, with time measured on a 0.5 s grid."""
    t_end = stream["t_end"].tolist()

    def correct(t, onset):
        return t + SPH <= onset <= t + SPH + SOP

    n_predicted = sum(any(correct(t, o) for t in alarms) for o in scored)
    false = sum(
        1
        for t in alarms
        if stream["label"][t_end.index(t)] == 0 and not any(correct(t, o) for o in onsets)
    )
    cells = set()  # 0.5 s cells of test time, by index
    for start in stream["t_start"]:
        cells.update(range(int(start * 2), int((start + hop) * 2)))
    warned = sum(1 for c in cells if any(t <= (c + 0.5) / 2 <= t + SPH + SOP for t in alarms))
    return (
        n_predicted,
        false,
        float(np.count_nonzero(stream["label"] == 0)) * hop / 3600,
        len(cells) / 2 / 3600,
        warned / len(cells),
    )


# -- correct alarms ----------------------------------------------------------------------


def test_an_alarm_predicts_onsets_from_sph_to_sph_plus_sop_ahead() -> None:
    alarm = np.array([100.0])
    onsets = [109.5, 110.0, 135.0, 160.0, 160.5]
    assert predicted_onsets(alarm, onsets, SPH, SOP).tolist() == [False, True, True, True, False]
    assert predicted_onsets(np.zeros(0), onsets, SPH, SOP).tolist() == [False] * 5


def test_a_seizure_is_predicted_if_any_alarm_is_correct() -> None:
    stream = make_stream([(0.0, 200)])
    result = score([20.0, 200.0], stream, scored=[250.0])
    assert (result.n_seizures, result.n_predicted, result.sensitivity) == (1, 1, 1.0)
    missed = score([20.0, 300.0], stream, scored=[250.0])
    assert missed.n_predicted == 0


# -- false alarms ------------------------------------------------------------------------


def test_false_alarms_are_interictal_alarms_without_an_onset_ahead() -> None:
    labels = np.zeros(300, dtype=np.int8)
    labels[100:200] = 1  # preictal
    labels[200:220] = -1  # excluded
    stream = make_stream([(0.0, 300)], labels)
    # t = 20: interictal, false. t = 240: preictal window. t = 420: excluded window.
    # t = 500: interictal, but a non-scored seizure starts at 530.
    # t = 560: interictal and the onset at 530 is behind it, false.
    result = score([20.0, 240.0, 420.0, 500.0, 560.0], stream, scored=[], onsets=[530.0])
    assert result.false_alarms == 2
    assert result.interictal_h == pytest.approx(180 * HOP / 3600)
    assert result.fpr_per_h == pytest.approx(2 / (180 * HOP / 3600))


def test_no_interictal_time_gives_an_undefined_rate() -> None:
    stream = make_stream([(0.0, 10)], np.ones(10, dtype=np.int8))
    result = score([], stream)
    assert result.interictal_h == 0.0
    assert math.isnan(result.fpr_per_h)
    assert math.isnan(score([], stream, scored=[]).sensitivity)


def test_alarm_times_must_be_window_end_times() -> None:
    stream = make_stream([(0.0, 10)])
    with pytest.raises(ValueError, match="end time"):
        score([3.0], stream)
    with pytest.raises(ValueError, match="end time"):
        score([22.0], stream)


# -- time in warning ---------------------------------------------------------------------


def test_overlapping_warnings_count_once() -> None:
    stream = make_stream([(0.0, 500)])  # 1000 s
    result = score([100.0, 110.0], stream)  # [100, 160] and [110, 170]: 70 s
    assert result.test_h == pytest.approx(1000 / 3600)
    assert result.tiw == pytest.approx(70 / 1000)
    assert result.warning_h == pytest.approx(70 / 3600)


def test_warnings_count_only_over_test_time() -> None:
    # Windows cover [0, 100) and [130, 230); a warning from 80 runs over the gap to 140.
    stream = make_stream([(0.0, 50), (130.0, 50)])
    result = score([80.0], stream)
    assert result.test_h == pytest.approx(200 / 3600)
    assert result.tiw == pytest.approx((20 + 10) / 200)
    # A warning from the last window end runs past the stream and covers nothing.
    assert score([230.0], stream).tiw == 0.0


def test_warning_seconds_handles_touching_and_empty_intervals() -> None:
    assert warning_seconds(np.array([0.0]), 10.0, np.array([0.0, 5.0]), np.array([5.0, 8.0])) == 8
    assert warning_seconds(np.zeros(0), 10.0, np.array([0.0]), np.array([5.0])) == 0.0
    assert warning_seconds(np.array([1.0]), 10.0, np.zeros(0), np.zeros(0)) == 0.0


def test_no_alarms_give_no_warning() -> None:
    result = score([], make_stream([(0.0, 100)]), scored=[150.0])
    assert (result.n_predicted, result.false_alarms, result.tiw) == (0, 0, 0.0)
    assert result.alarm_times == ()


# -- against the reference ---------------------------------------------------------------


@pytest.mark.parametrize("hop", [HOP, 4.0])
def test_scoring_matches_the_reference(rng: np.random.Generator, hop: float) -> None:
    for _ in range(30):
        segments, start = [], 0.0
        for _ in range(int(rng.integers(1, 4))):
            start += float(rng.integers(0, 3)) * 37.5  # gaps of 0, 37.5 or 75 s
            n = int(rng.integers(5, 80))
            segments.append((start, n))
            start += n * hop
        labels = np.repeat(rng.choice([0, 1, -1], size=40, p=[0.6, 0.3, 0.1]), 10)
        n_rows = sum(n for _, n in segments)
        stream = make_stream(segments, labels[:n_rows] if n_rows <= 400 else None, hop=hop)
        t_end = stream["t_end"]
        alarms = np.sort(rng.choice(t_end, size=int(rng.integers(0, 8)), replace=False))
        lo, hi = float(stream["t_start"][0]), float(t_end[-1]) + SPH + SOP
        onsets = (np.round(rng.uniform(lo, hi, size=4) * 2) / 2).tolist()
        scored = onsets[:2]
        result = score(alarms, stream, scored=scored, onsets=onsets, hop=hop)
        n_predicted, false, interictal_h, test_h, tiw = ref_score(
            alarms.tolist(), stream, scored, onsets, hop
        )
        assert (result.n_seizures, result.n_predicted) == (2, n_predicted)
        assert result.false_alarms == false
        assert result.interictal_h == pytest.approx(interictal_h)
        assert result.test_h == pytest.approx(test_h)
        assert result.tiw == pytest.approx(tiw, abs=1e-12)
        assert result.alarm_times == tuple(alarms.tolist())
