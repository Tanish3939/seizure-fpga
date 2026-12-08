"""Tests for seizure.data.labels on synthetic timelines (SPEC.md, Task 1.5, R5).

Times are placed relative to the configured horizons, so the tests follow the config.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from seizure.config import load_config
from seizure.data.labels import (
    EXCLUDED,
    INTERICTAL,
    PREICTAL,
    SCORABLE_MIN_COVERAGE,
    LabelParams,
    SeizureLabels,
    coverage,
    decide_inclusion,
    label_windows,
    leading_flags,
    preictal_span,
    seizure_labels,
)
from seizure.data.timeline import Seizure

WIDTH = 4.0  # window length in seconds for the direct label_windows tests
ONSET = 50_000.0
SCORABLE = SeizureLabels(leading=(True,), coverage=(1.0,), scorable=(True,))


@pytest.fixture
def params(default_config_path: Path) -> LabelParams:
    p = LabelParams.from_config(load_config(default_config_path))
    # The tests below rely on the interictal margin reaching past the preictal span.
    assert p.interictal_margin_s > p.sph_s + p.sop_s
    return p


def _seizures(*pairs: tuple[float, float]) -> list[Seizure]:
    return [Seizure("chb90_01.edf", float(a), float(b)) for a, b in pairs]


def _label(starts, seizures, flags, params, width=WIDTH):
    t_start = np.asarray(starts, dtype=np.float64)
    return label_windows(t_start, t_start + width, seizures, flags, params)


def test_label_params_come_from_the_config(default_config_path: Path) -> None:
    cfg = load_config(default_config_path)
    p = LabelParams.from_config(cfg)
    assert p.sph_s == cfg.labels.sph_min * 60
    assert p.sop_s == cfg.labels.sop_min * 60
    assert p.leading_gap_s == cfg.labels.leading_gap_min * 60
    assert p.interictal_margin_s == cfg.labels.interictal_margin_h * 3600
    assert p.min_leading_seizures == cfg.labels.min_leading_seizures
    assert p.min_interictal_h == cfg.labels.min_interictal_h
    assert p.max_seizures_per_day == cfg.labels.max_seizures_per_day


# -- leading seizures -------------------------------------------------------------------


def test_first_seizure_is_always_leading(params: LabelParams) -> None:
    assert leading_flags(_seizures((10, 20)), params.leading_gap_s) == [True]
    assert leading_flags([], params.leading_gap_s) == []


def test_leading_gap_boundary_is_inclusive(params: LabelParams) -> None:
    gap = params.leading_gap_s
    first = (1000, 1100)
    exactly = _seizures(first, (1100 + gap, 1160 + gap))
    short = _seizures(first, (1099 + gap, 1159 + gap))
    assert leading_flags(exactly, gap) == [True, True]
    assert leading_flags(short, gap) == [True, False]


def test_gap_counts_from_the_previous_seizure_not_the_previous_leading_one(
    params: LabelParams,
) -> None:
    gap = params.leading_gap_s
    pairs, t = [], 0.0
    for _ in range(4):  # a cluster: each seizure starts half a gap after the last one ends
        pairs.append((t, t + 60))
        t += 60 + gap / 2
    last_offset = pairs[-1][1]
    pairs.append((last_offset + gap, last_offset + gap + 60))
    assert leading_flags(_seizures(*pairs), gap) == [True, False, False, False, True]


def test_gap_counts_from_the_latest_earlier_offset(params: LabelParams) -> None:
    gap = params.leading_gap_s
    long_event = (0, 10 * gap)
    inside = (60, 120)  # ends long before the long event does
    later = (11 * gap - 1, 11 * gap + 59)  # a full gap after `inside`, not after `long_event`
    assert leading_flags(_seizures(long_event, inside, later), gap) == [True, False, False]


# -- scorable seizures ------------------------------------------------------------------


def test_preictal_span(params: LabelParams) -> None:
    assert preictal_span(ONSET, params) == (
        ONSET - params.sph_s - params.sop_s,
        ONSET - params.sph_s,
    )


def test_coverage() -> None:
    assert coverage(0, 100, [(0, 100)]) == 1
    assert coverage(0, 100, [(-50, 25), (75, 500)]) == 0.5
    assert coverage(0, 100, [(200, 300)]) == 0
    assert coverage(0, 100, []) == 0
    assert coverage(5, 5, [(0, 10)]) == 0


@pytest.mark.parametrize(("shortfall_s", "scorable"), [(0.0, True), (1.0, False)])
def test_scorable_needs_80_percent_of_the_preictal_span(
    make_timeline, params: LabelParams, shortfall_s: float, scorable: bool
) -> None:
    lo, hi = preictal_span(ONSET, params)
    start = hi - SCORABLE_MIN_COVERAGE * (hi - lo) + shortfall_s
    timeline = make_timeline([(start, ONSET + 600 - start)], [(ONSET, ONSET + 60)])
    flags = seizure_labels(timeline, params)
    assert flags.leading == (True,)
    assert flags.coverage[0] == pytest.approx(SCORABLE_MIN_COVERAGE - shortfall_s / (hi - lo))
    assert flags.scorable == (scorable,)
    assert flags.scorable_ids == ([0] if scorable else [])


def test_files_without_every_channel_do_not_cover_the_span(
    make_timeline, params: LabelParams
) -> None:
    lo, hi = preictal_span(ONSET, params)
    mid = (lo + hi) / 2
    seizures = [(ONSET, ONSET + 60)]
    first, second = (lo - 600, mid - lo + 600), (mid, ONSET + 600 - mid)  # split at mid-span
    flags = seizure_labels(make_timeline([(*first, False), second], seizures), params)
    assert flags.coverage[0] == pytest.approx(0.5)
    assert flags.scorable == (False,)
    assert seizure_labels(make_timeline([first, second], seizures), params).scorable == (True,)


def test_gaps_do_not_cover_the_span(make_timeline, params: LabelParams) -> None:
    lo, hi = preictal_span(ONSET, params)
    span = hi - lo
    first_end, second_start = lo + 0.3 * span, lo + 0.6 * span
    segments = [(lo - 600, first_end - lo + 600), (second_start, ONSET + 600 - second_start)]
    flags = seizure_labels(make_timeline(segments, [(ONSET, ONSET + 60)]), params)
    assert flags.coverage[0] == pytest.approx(0.7)
    assert flags.scorable == (False,)


def test_a_non_leading_seizure_is_never_scorable(make_timeline, params: LabelParams) -> None:
    first = ONSET
    second = first + 60 + params.leading_gap_s / 2
    timeline = make_timeline([(0, second + 600)], [(first, first + 60), (second, second + 60)])
    flags = seizure_labels(timeline, params)
    assert flags.leading == (True, False)
    assert flags.coverage == pytest.approx((1.0, 1.0))
    assert flags.scorable == (True, False)


# -- window labels ----------------------------------------------------------------------


def test_preictal_windows_lie_wholly_inside_the_span(params: LabelParams) -> None:
    lo, hi = preictal_span(ONSET, params)
    starts = [lo, lo - 1, hi - WIDTH, hi - WIDTH + 1, (lo + hi) / 2]
    label, seizure_id = _label(starts, _seizures((ONSET, ONSET + 60)), SCORABLE, params)
    assert label.tolist() == [PREICTAL, EXCLUDED, PREICTAL, EXCLUDED, PREICTAL]
    assert seizure_id.tolist() == [0, -1, 0, -1, 0]


def test_horizon_ictal_and_postictal_windows_are_excluded(params: LabelParams) -> None:
    offset = ONSET + 100
    starts = [
        ONSET - params.sph_s,  # the horizon
        ONSET - WIDTH,  # touches the onset
        ONSET - 2,  # straddles the onset
        ONSET,  # ictal
        offset - 2,  # straddles the offset
        offset,  # postictal
        offset + params.interictal_margin_s - 1,  # one second short of interictal
    ]
    label, seizure_id = _label(starts, _seizures((ONSET, offset)), SCORABLE, params)
    assert (label == EXCLUDED).all()
    assert (seizure_id == -1).all()


def test_interictal_margin_boundaries(params: LabelParams) -> None:
    offset, margin = ONSET + 100, params.interictal_margin_s
    starts = [
        ONSET - margin - WIDTH,
        ONSET - margin - WIDTH + 1,
        offset + margin,
        offset + margin - 1,
    ]
    label, _ = _label(starts, _seizures((ONSET, offset)), SCORABLE, params)
    assert label.tolist() == [INTERICTAL, EXCLUDED, INTERICTAL, EXCLUDED]


def test_every_seizure_keeps_interictal_away_leading_or_not(params: LabelParams) -> None:
    first, second = ONSET, ONSET + 600  # the second seizure is not leading
    flags = SeizureLabels((True, False), (1.0, 1.0), (True, False))
    margin = params.interictal_margin_s
    starts = [first + 60 + margin, second + 60 + margin]
    label, _ = _label(starts, _seizures((first, first + 60), (second, second + 60)), flags, params)
    assert label.tolist() == [EXCLUDED, INTERICTAL]


@pytest.mark.parametrize(
    "flags",
    [
        SeizureLabels((False,), (1.0,), (False,)),
        SeizureLabels((True,), (0.5,), (False,)),
    ],
    ids=["not leading", "leading but not scorable"],
)
def test_spans_of_unscorable_seizures_are_excluded(
    params: LabelParams, flags: SeizureLabels
) -> None:
    lo, hi = preictal_span(ONSET, params)
    starts = np.arange(lo, hi - WIDTH + 1, WIDTH)
    label, seizure_id = _label(starts, _seizures((ONSET, ONSET + 60)), flags, params)
    assert (label == EXCLUDED).all()
    assert (seizure_id == -1).all()


def test_with_no_horizon_the_span_ends_at_onset(params: LabelParams) -> None:
    no_sph = replace(params, sph_s=0.0)
    label, _ = _label(
        [ONSET - WIDTH, ONSET - WIDTH + 1], _seizures((ONSET, ONSET + 60)), SCORABLE, no_sph
    )
    assert label.tolist() == [PREICTAL, EXCLUDED]


def test_a_window_overlapping_a_seizure_is_never_preictal(params: LabelParams) -> None:
    # Only possible when the leading gap is shorter than SPH + SOP: an earlier seizure then
    # sits inside a later leading seizure's preictal span.
    short_gap = replace(params, leading_gap_s=60.0)
    lo, hi = preictal_span(ONSET, short_gap)
    early = (lo + 100, lo + 160)
    seizures = _seizures(early, (ONSET, ONSET + 60))
    flags = SeizureLabels((True, True), (1.0, 1.0), (False, True))
    starts = np.arange(lo, hi - WIDTH + 1, 2.0)
    label, seizure_id = _label(starts, seizures, flags, short_gap)
    touching = (starts < early[1]) & (starts + WIDTH > early[0])
    assert touching.sum() > 0
    assert (label[touching] == EXCLUDED).all()
    assert (label[~touching] == PREICTAL).all()
    assert (seizure_id[~touching] == 1).all()


# -- patient inclusion ------------------------------------------------------------------

DAY_S = 86_400.0


def test_a_case_meeting_every_rule_is_included(params: LabelParams) -> None:
    ok = decide_inclusion(params.min_leading_seizures, params.min_interictal_h, 1, DAY_S, params)
    assert ok.included
    assert ok.reasons == ()
    assert ok.seizures_per_day == 1


def test_each_inclusion_rule(params: LabelParams) -> None:
    n, hours = params.min_leading_seizures, params.min_interictal_h
    max_per_day = int(params.max_seizures_per_day)

    few = decide_inclusion(n - 1, hours, 1, DAY_S, params)
    assert not few.included
    assert few.reasons == (f"{n - 1} scorable leading seizure(s), fewer than {n}",)

    short = decide_inclusion(n, hours - 0.01, 1, DAY_S, params)
    assert not short.included
    assert len(short.reasons) == 1 and "interictal hours, fewer than" in short.reasons[0]

    at_most = decide_inclusion(n, hours, max_per_day, DAY_S, params)
    assert at_most.included  # "at most" includes the limit itself

    over = decide_inclusion(n, hours, max_per_day + 1, DAY_S, params)
    assert not over.included
    assert len(over.reasons) == 1 and "seizures per recorded day, more than" in over.reasons[0]

    rate_uses_recorded_time = decide_inclusion(n, hours, max_per_day, DAY_S / 2, params)
    assert rate_uses_recorded_time.seizures_per_day == 2 * max_per_day
    assert not rate_uses_recorded_time.included


def test_every_failed_rule_is_listed(params: LabelParams) -> None:
    result = decide_inclusion(0, 0.0, 1000, DAY_S, params)
    assert not result.included
    assert len(result.reasons) == 3


def test_nothing_recorded_is_never_included(params: LabelParams) -> None:
    result = decide_inclusion(params.min_leading_seizures, params.min_interictal_h, 1, 0.0, params)
    assert not result.included
    assert result.seizures_per_day == float("inf")
