"""Tests for seizure.eval.alarms (Task 2.1), against slow loop references (R13)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from seizure.config import load_config
from seizure.data import labels as data_labels
from seizure.eval.alarms import (
    INTERICTAL,
    PERCENTILE_STEP,
    alarm_rows,
    choose_threshold,
    interictal_hours,
    onset_ahead,
    raise_alarms,
    search_threshold,
    smooth,
    stream_breaks,
)

# -- slow references -------------------------------------------------------------------


def ref_smooth(scores, breaks, n):
    out = []
    run_start = 0
    for i in range(len(scores)):
        if i == 0 or breaks[i]:
            run_start = i
        first = max(run_start, i - n + 1)
        window = scores[first : i + 1]
        out.append(sum(window) / len(window))
    return np.array(out)


def ref_alarm_rows(t_end, smoothed, thr, refractory_s):
    rows, last = [], None
    for i in range(len(t_end)):
        if smoothed[i] > thr and (last is None or t_end[i] - last >= refractory_s):
            rows.append(i)
            last = t_end[i]
    return rows


def ref_false_alarms(rows, labels, t_end, onsets, sph_s, sop_s):
    count = 0
    for i in rows:
        excused = any(t_end[i] + sph_s <= o <= t_end[i] + sph_s + sop_s for o in onsets)
        if labels[i] == INTERICTAL and not excused:
            count += 1
    return count


def ref_search(scores, labels, t_end, breaks, n, target, refractory_s, hop_s, sph_s, sop_s, onsets):
    smoothed = ref_smooth(scores, breaks, n)
    hours = sum(1 for label in labels if label == INTERICTAL) * hop_s / 3600.0
    steps = [i * PERCENTILE_STEP for i in range(int(100 / PERCENTILE_STEP) + 1)]
    for thr in sorted(set(np.percentile(smoothed, steps).tolist())):
        rows = ref_alarm_rows(t_end, smoothed, thr, refractory_s)
        if ref_false_alarms(rows, labels, t_end, onsets, sph_s, sop_s) <= target * hours + 1e-9:
            return thr
    raise AssertionError("no threshold met the target")


def random_stream(rng, n_segments=3, length=300, hop=2.0):
    """A stream of segments separated by gaps, with smooth scores and mixed labels."""
    t_end, breaks, start = [], [], 0.0
    for _ in range(n_segments):
        start += float(rng.integers(0, 400))  # a gap, sometimes none
        ends = start + hop * np.arange(1, length + 1)
        t_end.append(ends)
        breaks.append(np.arange(length) == 0)
        start = ends[-1]
    t_end = np.concatenate(t_end)
    scores = np.cumsum(rng.normal(size=t_end.size)) * 0.3 + rng.normal(size=t_end.size)
    labels = rng.choice([INTERICTAL, 1, -1], size=t_end.size, p=[0.7, 0.2, 0.1])
    # labels come in runs, as on a real timeline
    labels = np.repeat(labels[::20], 20)[: t_end.size]
    return scores, labels, t_end, np.concatenate(breaks)


# -- smooth ------------------------------------------------------------------------------


def test_smooth_averages_the_available_windows_after_a_break() -> None:
    scores = np.array([3.0, 6.0, 9.0, 12.0, 100.0, 200.0])
    breaks = np.array([True, False, False, False, True, False])
    assert np.allclose(smooth(scores, breaks, 3), [3.0, 4.5, 6.0, 9.0, 100.0, 150.0])


def test_smooth_treats_the_first_window_as_a_break() -> None:
    assert np.allclose(smooth(np.array([2.0, 4.0]), np.zeros(2, dtype=bool), 5), [2.0, 3.0])


def test_smooth_with_one_window_is_the_identity(rng: np.random.Generator) -> None:
    scores = rng.normal(size=50)
    assert np.array_equal(smooth(scores, rng.random(50) < 0.1, 1), scores)


@pytest.mark.parametrize("n", [1, 2, 7, 30, 400])
def test_smooth_matches_the_loop(rng: np.random.Generator, n: int) -> None:
    scores = rng.normal(size=1000) * 5 + 3
    breaks = rng.random(1000) < 0.02
    assert np.allclose(smooth(scores, breaks, n), ref_smooth(scores, breaks, n), rtol=0, atol=1e-9)


def test_smooth_checks_its_input() -> None:
    with pytest.raises(ValueError, match="1-D"):
        smooth(np.zeros(3), np.zeros(4, dtype=bool), 2)
    with pytest.raises(ValueError, match="at least 1"):
        smooth(np.zeros(3), np.zeros(3, dtype=bool), 0)
    with pytest.raises(ValueError, match="finite"):
        smooth(np.array([0.0, np.nan]), np.zeros(2, dtype=bool), 2)
    assert smooth(np.zeros(0), np.zeros(0, dtype=bool), 3).size == 0


# -- stream_breaks -----------------------------------------------------------------------


def test_stream_breaks_restart_at_segments_and_jumps() -> None:
    segment_break = np.array([True, False, False, False, True, False, False, False])
    rows = np.array([1, 2, 3, 4, 5, 7])
    assert stream_breaks(rows, segment_break).tolist() == [True, False, False, True, False, True]
    assert segment_break.tolist() == [True, False, False, False, True, False, False, False]
    assert stream_breaks(np.zeros(0, dtype=np.int64), segment_break).size == 0


def test_stream_breaks_match_the_loop(rng: np.random.Generator) -> None:
    segment_break = rng.random(500) < 0.05
    rows = np.flatnonzero(rng.random(500) < 0.8)
    expected = [
        k == 0 or bool(segment_break[r]) or r != rows[k - 1] + 1 for k, r in enumerate(rows)
    ]
    assert stream_breaks(rows, segment_break).tolist() == expected


# -- raise_alarms ------------------------------------------------------------------------


def test_alarms_wait_at_least_the_refractory_period() -> None:
    t_end = np.arange(2.0, 42.0, 2.0)  # 2, 4, ..., 40
    smoothed = np.ones(t_end.size)
    assert raise_alarms(t_end, smoothed, 0.5, 10.0).tolist() == [2.0, 12.0, 22.0, 32.0]
    assert raise_alarms(t_end, smoothed, 0.5, 9.0).tolist() == [2.0, 12.0, 22.0, 32.0]
    assert raise_alarms(t_end, smoothed, 0.5, 11.0).tolist() == [2.0, 14.0, 26.0, 38.0]


def test_alarms_need_a_score_strictly_above_the_threshold() -> None:
    t_end = np.array([1.0, 2.0, 3.0])
    assert raise_alarms(t_end, np.array([0.5, 0.7, 0.9]), 0.7, 0.0).tolist() == [3.0]


def test_a_zero_refractory_period_lets_every_window_alarm() -> None:
    t_end = np.array([1.0, 2.0, 3.0, 4.0])
    smoothed = np.array([1.0, 1.0, 0.0, 1.0])
    assert raise_alarms(t_end, smoothed, 0.5, 0.0).tolist() == [1.0, 2.0, 4.0]


def test_the_refractory_period_runs_through_recording_gaps() -> None:
    t_end = np.array([10.0, 12.0, 1000.0, 1002.0, 1004.0])
    smoothed = np.ones(5)
    assert raise_alarms(t_end, smoothed, 0.0, 991.0).tolist() == [10.0, 1002.0]


@pytest.mark.parametrize("refractory_s", [0.0, 2.0, 10.0, 61.0, 1800.0])
def test_alarms_match_the_loop(rng: np.random.Generator, refractory_s: float) -> None:
    for _ in range(20):
        scores, _, t_end, breaks = random_stream(rng)
        smoothed = smooth(scores, breaks, 5)
        thr = float(np.quantile(smoothed, rng.random()))
        expected = ref_alarm_rows(t_end, smoothed, thr, refractory_s)
        assert alarm_rows(t_end, smoothed, thr, refractory_s).tolist() == expected


def test_alarms_check_their_input() -> None:
    with pytest.raises(ValueError, match="increase"):
        raise_alarms(np.array([2.0, 2.0]), np.ones(2), 0.0, 1.0)
    with pytest.raises(ValueError, match="refractory"):
        raise_alarms(np.array([1.0, 2.0]), np.ones(2), 0.0, -1.0)
    with pytest.raises(ValueError, match="1-D"):
        raise_alarms(np.array([1.0, 2.0]), np.ones(3), 0.0, 1.0)


# -- onsets, interictal time -------------------------------------------------------------


def test_onset_ahead_uses_the_closed_prediction_window() -> None:
    alarms = np.array([100.0, 200.0, 300.0])
    # windows [110, 160], [210, 260], [310, 360]
    assert onset_ahead(alarms, [110.0, 261.0, 360.0], 10.0, 50.0).tolist() == [True, False, True]
    assert onset_ahead(alarms, [], 10.0, 50.0).tolist() == [False, False, False]


def test_interictal_hours_count_interictal_windows_times_the_hop() -> None:
    labels = np.array([INTERICTAL] * 1800 + [1] * 100 + [-1] * 50)
    assert interictal_hours(labels, 2.0) == pytest.approx(1.0)


def test_the_interictal_label_matches_the_data_labels() -> None:
    assert data_labels.INTERICTAL == INTERICTAL


# -- threshold search --------------------------------------------------------------------


def _search(scores, labels, t_end, breaks, **kw):
    params = dict(
        smooth_windows=1,
        target_fpr_per_h=1e-6,
        refractory_s=10.0,
        hop_s=1.0,
        sph_s=0.0,
        sop_s=1.0,
        onsets=(),
    )
    params.update(kw)
    return search_threshold(scores, labels, t_end, breaks, **params)


def test_the_search_takes_the_lowest_passing_threshold_even_above_a_failing_one() -> None:
    # Window 0 (excluded) scores 2; interictal windows 5 and 15 score 3 and 1.
    # Threshold in [1, 2): window 0 alarms and its refractory period hides window 5.
    # Threshold in [2, 3): window 5 alarms, a false alarm. At 3 or above nothing alarms.
    scores = np.zeros(20)
    scores[[0, 5, 15]] = [2.0, 3.0, 1.0]
    labels = np.full(20, INTERICTAL)
    labels[0] = -1
    t_end = np.arange(1.0, 21.0)
    breaks = np.zeros(20, dtype=bool)
    choice = _search(scores, labels, t_end, breaks)
    assert choice.threshold == pytest.approx(np.percentile(scores, 89.5))
    assert 1.0 <= choice.threshold < 2.0
    assert choice.false_alarms == 0
    assert (
        _search(scores, labels, t_end, breaks).n_candidates
        == np.unique(np.percentile(scores, np.arange(0, 100.25, 0.5))).size
    )
    above = ref_alarm_rows(t_end, scores, 2.5, 10.0)
    assert ref_false_alarms(above, labels, t_end, (), 0.0, 1.0) == 1


def test_a_count_exactly_at_the_target_passes() -> None:
    # 3600 interictal windows of 1 s: one hour. Target 1 false alarm per hour.
    scores = np.zeros(3600)
    scores[100] = 5.0
    labels = np.full(3600, INTERICTAL)
    t_end = np.arange(1.0, 3601.0)
    breaks = np.zeros(3600, dtype=bool)
    choice = _search(scores, labels, t_end, breaks, target_fpr_per_h=1.0, refractory_s=1e6)
    assert choice.false_alarms == 1
    assert choice.threshold == pytest.approx(0.0)
    assert choice.fpr_per_h == pytest.approx(1.0)


def test_an_onset_ahead_excuses_an_alarm() -> None:
    scores = np.zeros(100)
    scores[10] = 4.0
    labels = np.full(100, INTERICTAL)
    t_end = np.arange(1.0, 101.0)
    breaks = np.zeros(100, dtype=bool)
    # The alarm at t = 11 counts as false unless an onset lies in [11 + 5, 11 + 5 + 20].
    assert _search(scores, labels, t_end, breaks, sph_s=5.0, sop_s=20.0).threshold >= 4.0
    excused = _search(scores, labels, t_end, breaks, sph_s=5.0, sop_s=20.0, onsets=[30.0])
    assert excused.threshold < 4.0
    assert excused.false_alarms == 0


def test_the_search_needs_interictal_windows() -> None:
    with pytest.raises(ValueError, match="no interictal"):
        _search(np.zeros(5), np.ones(5), np.arange(1.0, 6.0), np.zeros(5, dtype=bool))


def test_the_search_matches_the_loop(rng: np.random.Generator) -> None:
    for trial in range(25):
        scores, labels, t_end, breaks = random_stream(rng)
        onsets = rng.uniform(t_end[0], t_end[-1], size=trial % 4).tolist()
        params = dict(
            smooth_windows=int(rng.integers(1, 12)),
            target_fpr_per_h=float(rng.choice([1.0, 5.0, 20.0])),
            refractory_s=float(rng.choice([30.0, 60.0, 300.0])),
            hop_s=2.0,
            sph_s=10.0,
            sop_s=50.0,
        )
        choice = search_threshold(scores, labels, t_end, breaks, onsets=onsets, **params)
        expected = ref_search(
            scores,
            labels,
            t_end,
            breaks,
            params["smooth_windows"],
            params["target_fpr_per_h"],
            params["refractory_s"],
            params["hop_s"],
            params["sph_s"],
            params["sop_s"],
            onsets,
        )
        assert choice.threshold == pytest.approx(expected, abs=1e-9)


def test_choose_threshold_reads_its_settings_from_the_config(
    default_config_path: Path, rng: np.random.Generator
) -> None:
    cfg = load_config(default_config_path)
    scores, labels, t_end, breaks = random_stream(rng, n_segments=4, length=3000)
    onsets = [float(t_end[5000])]
    thr = choose_threshold(scores, labels, cfg, t_end=t_end, segment_break=breaks, onsets=onsets)
    expected = ref_search(
        scores,
        labels,
        t_end,
        breaks,
        cfg.alarms.smooth_windows,
        cfg.alarms.target_fpr_per_h,
        (cfg.labels.sph_min + cfg.labels.sop_min) * 60.0,
        cfg.data.eval_hop_s,
        cfg.labels.sph_min * 60.0,
        cfg.labels.sop_min * 60.0,
        onsets,
    )
    assert thr == pytest.approx(expected, abs=1e-9)
    # A looser target can only admit more candidates, so the lowest one cannot rise.
    looser = load_config(default_config_path, ["alarms.target_fpr_per_h=50"])
    kwargs = dict(t_end=t_end, segment_break=breaks, onsets=onsets)
    assert choose_threshold(scores, labels, looser, **kwargs) <= thr
