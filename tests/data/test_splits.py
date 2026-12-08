"""Tests for seizure.data.splits (SPEC.md, Task 1.7; R1, R2, R6).

The leakage property test (Phase 1, required test 2) runs here on seeded random
synthetic cases (docs/decisions.md, D15). For every fold it checks, sample by sample,
that no training or validation window holds a sample of the test block or of the
boundary buffer around it. ``build-data`` runs :func:`check_fold` on every fold of
every real included case as well.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from seizure.config import load_config
from seizure.data.labels import LabelParams, preictal_span, seizure_labels
from seizure.data.splits import (
    MIN_BLOCKS,
    Block,
    Fold,
    LeakageError,
    SplitError,
    assign_blocks,
    check_fold,
    cross_patient_folds,
    fold_class_counts,
    load_folds,
    make_blocks,
    make_folds,
    rows_from_ranges,
    save_folds,
)
from seizure.data.timeline import Seizure
from seizure.data.windows import WindowParams, build_windows

LOW_FS = 2.0  # the brute-force property runs at 2 Hz, where every sample time is exact
N_RANDOM_CASES = 40
N_REAL_RATE_CASES = 3
HOUR = 3600.0


@pytest.fixture
def cfg(default_config_path: Path):
    return load_config(default_config_path)


@pytest.fixture
def params(cfg) -> LabelParams:
    return LabelParams.from_config(cfg)


def _window_params(cfg, fs: float) -> WindowParams:
    """The configured window and hops, in seconds, at sampling rate ``fs``."""
    return WindowParams(
        fs=fs,
        window_samples=round(cfg.data.window_s * fs),
        train_hop_samples=round(cfg.data.train_hop_s * fs),
        eval_hop_samples=round(cfg.data.eval_hop_s * fs),
    )


def _seizures(*pairs: tuple[float, float]) -> list[Seizure]:
    return [Seizure("chb90_01.edf", float(a), float(b)) for a, b in pairs]


# -- blocks -----------------------------------------------------------------------------


def test_blocks_are_cut_at_midpoints(params: LabelParams) -> None:
    seizures = _seizures((10_000, 10_100), (30_000, 30_100), (50_000, 50_100))
    blocks = make_blocks(seizures, [0, 1, 2], 60_000, params)
    assert [(b.start_s, b.end_s) for b in blocks] == [
        (0, 20_050),
        (20_050, 40_050),
        (40_050, 60_000),
    ]
    assert [b.id for b in blocks] == [0, 1, 2]
    assert [b.seizure_id for b in blocks] == [0, 1, 2]
    assert [b.onset_s for b in blocks] == [10_000, 30_000, 50_000]


def test_a_cut_never_splits_a_preictal_span(params: LabelParams) -> None:
    span = params.sph_s + params.sop_s
    assert span > 600  # so the midpoint below lies inside the later preictal span
    seizures = _seizures((10_000, 10_100), (10_700 + span, 10_760 + span))
    blocks = make_blocks(seizures, [0, 1], 50_000, params)
    lo, _ = preictal_span(seizures[1].onset_s, params)
    assert blocks[0].end_s == blocks[1].start_s == lo


def test_a_cut_never_falls_before_the_earlier_seizure_ends(params: LabelParams) -> None:
    seizures = _seizures((10_000, 10_100), (10_400, 10_460))
    assert seizures[1].onset_s - params.sph_s - params.sop_s < seizures[0].offset_s
    blocks = make_blocks(seizures, [0, 1], 50_000, params)
    assert blocks[0].end_s == 10_100


def test_only_scorable_seizures_make_blocks(params: LabelParams) -> None:
    seizures = _seizures((10_000, 10_100), (12_000, 12_050), (30_000, 30_100))
    blocks = make_blocks(seizures, [2, 0], 40_000, params)  # in any order
    assert [b.seizure_id for b in blocks] == [0, 2]
    assert (blocks[0].start_s, blocks[0].end_s, blocks[1].end_s) == (0, 20_050, 40_000)
    assert make_blocks(seizures, [], 40_000, params) == []
    with pytest.raises(SplitError, match="not increasing"):
        make_blocks(seizures, [0, 2], 15_000, params)  # the case ends before the last cut


def test_windows_belong_to_the_block_that_wholly_contains_them() -> None:
    blocks = [Block(0, 0.0, 100.0, 0, 50.0), Block(1, 100.0, 250.0, 1, 200.0)]
    t_start = np.array([0.0, 96.0, 97.0, 100.0, 246.0, 247.0, 300.0])
    assert assign_blocks(t_start, t_start + 4, blocks).tolist() == [0, 0, -1, 1, 1, -1, -1]
    assert assign_blocks(t_start, t_start + 4, []).tolist() == [-1] * 7


# -- folds on a fixed case --------------------------------------------------------------


@pytest.fixture
def five_seizures(make_timeline, cfg, params):
    """One long usable file with five scorable leading seizures three hours apart.

    The interictal margin is cut to one hour so the windows around each cut are labelled,
    and the seizures last 61 s so each cut falls between sample-hop positions: windows of
    both tables straddle every cut.
    """
    p = replace(params, interictal_margin_s=HOUR)
    onsets = [2 * HOUR + 3 * HOUR * k for k in range(5)]
    timeline = make_timeline([(0.0, 18 * HOUR)], [(t, t + 61) for t in onsets], fs=LOW_FS)
    flags = seizure_labels(timeline, p)
    assert flags.scorable_ids == [0, 1, 2, 3, 4]
    blocks = make_blocks(timeline.seizures, flags.scorable_ids, timeline.end_s, p)
    train, stream = build_windows(timeline, flags, p, _window_params(cfg, LOW_FS), blocks)
    return timeline, blocks, train, stream


def test_fold_structure(five_seizures) -> None:
    _, blocks, train, stream = five_seizures
    folds = make_folds(train, stream, blocks, buffer_s=0.0)
    assert [f.name for f in folds] == [f"loso_{i:02d}" for i in range(5)] + ["chronological"]
    for i, fold in enumerate(folds[:5]):
        assert fold.scheme == "loso"
        assert fold.test_block == i
        assert fold.val_blocks == ((4,) if i != 4 else (3,))  # the latest other block (O2)
        assert set(fold.train_blocks) == {0, 1, 2, 3, 4} - {i, *fold.val_blocks}
        test_rows = rows_from_ranges(fold.test_stream_rows)
        np.testing.assert_array_equal(test_rows, np.flatnonzero(stream["block_id"] == i))
    chrono = folds[-1]
    assert (chrono.scheme, chrono.test_block, chrono.val_blocks) == ("chronological", 4, (3,))
    assert chrono.train_blocks == (0, 1, 2)
    assert replace(chrono, name="loso_04", scheme="loso") == folds[4]


def test_windows_straddling_a_cut_are_never_used(five_seizures) -> None:
    _, blocks, train, stream = five_seizures
    assert (train["block_id"] == -1).sum() >= 4 and (stream["block_id"] == -1).sum() >= 4
    for fold in make_folds(train, stream, blocks, buffer_s=0.0):
        used = [
            train["block_id"][rows_from_ranges(fold.train_rows)],
            train["block_id"][rows_from_ranges(fold.val_rows)],
            stream["block_id"][rows_from_ranges(fold.val_stream_rows)],
            stream["block_id"][rows_from_ranges(fold.test_stream_rows)],
        ]
        assert all((ids >= 0).all() for ids in used)


def test_the_buffer_drops_windows_near_the_test_block(five_seizures, cfg) -> None:
    _, blocks, train, stream = five_seizures
    buffer_s = cfg.splits.boundary_buffer_min * 60.0
    assert buffer_s > 0
    plain = make_folds(train, stream, blocks, buffer_s=0.0)
    buffered = make_folds(train, stream, blocks, buffer_s=buffer_s)
    for loose, tight in zip(plain, buffered, strict=True):
        test = blocks[tight.test_block]
        for field, table in (("train_rows", train), ("val_rows", train)):
            before = rows_from_ranges(getattr(loose, field))
            after = rows_from_ranges(getattr(tight, field))
            dropped = np.setdiff1d(before, after)
            assert np.isin(after, before).all()
            rows = table[dropped]
            assert (
                (rows["t_end"] > test.start_s - buffer_s)
                & (rows["t_start"] < test.end_s + buffer_s)
            ).all()
            kept = table[after]
            assert (
                (kept["t_end"] <= test.start_s - buffer_s)
                | (kept["t_start"] >= test.end_s + buffer_s)
            ).all()
        assert tight.test_stream_rows == loose.test_stream_rows  # the test block stays whole
    assert sum(len(rows_from_ranges(f.train_rows)) for f in buffered) < sum(
        len(rows_from_ranges(f.train_rows)) for f in plain
    )


def test_folds_need_three_blocks(five_seizures) -> None:
    _, blocks, train, stream = five_seizures
    assert MIN_BLOCKS == 3
    with pytest.raises(SplitError, match="at least 3"):
        make_folds(train, stream, blocks[:2], buffer_s=0.0)


def test_fold_class_counts(five_seizures) -> None:
    _, blocks, train, stream = five_seizures
    fold = make_folds(train, stream, blocks, buffer_s=0.0)[0]
    counts = fold_class_counts(fold, train, stream)
    tr = train["label"][rows_from_ranges(fold.train_rows)]
    va = train["label"][rows_from_ranges(fold.val_rows)]
    vs = stream["label"][rows_from_ranges(fold.val_stream_rows)]
    assert counts == {
        "train_preictal": int((tr == 1).sum()),
        "train_interictal": int((tr == 0).sum()),
        "val_preictal": int((va == 1).sum()),
        "val_interictal": int((va == 0).sum()),
        "val_stream_interictal": int((vs == 0).sum()),
    }
    assert min(counts.values()) > 0
    preictal = np.flatnonzero((train["label"] == 1) & (train["block_id"] == fold.val_blocks[0]))
    one_class = replace(fold, val_rows=((int(preictal[0]), int(preictal[-1]) + 1),))
    assert fold_class_counts(one_class, train, stream)["val_interictal"] == 0


def test_rows_from_ranges() -> None:
    assert rows_from_ranges(((0, 3), (5, 7))).tolist() == [0, 1, 2, 5, 6]
    empty = rows_from_ranges(())
    assert empty.size == 0 and empty.dtype == np.int64


def test_folds_round_trip(five_seizures, tmp_path: Path) -> None:
    _, blocks, train, stream = five_seizures
    folds = make_folds(train, stream, blocks, buffer_s=600.0)
    path = tmp_path / "chb90" / "folds.json"
    save_folds(path, "chb90", blocks, folds, meta={"included": True, "seed": 7})
    blocks_back, folds_back, meta = load_folds(path)
    assert blocks_back == blocks
    assert folds_back == folds
    assert meta["case"] == "chb90" and meta["included"] is True and meta["seed"] == 7
    stored = json.loads(path.read_text(encoding="utf-8"))
    for fold, data in zip(folds, stored["folds"], strict=True):
        assert data["n_train"] == rows_from_ranges(fold.train_rows).size
        assert data["n_test_stream"] == rows_from_ranges(fold.test_stream_rows).size
    stored["version"] = 99
    path.write_text(json.dumps(stored), encoding="utf-8")
    with pytest.raises(SplitError, match="version 99"):
        load_folds(path)


# -- check_fold catches planted leaks ---------------------------------------------------


def _check(fold: Fold, five_seizures, cfg, train=None) -> None:
    timeline, blocks, train_table, stream = five_seizures
    check_fold(
        fold,
        train_table if train is None else train,
        stream,
        blocks,
        [s.start_s for s in timeline.segments],
        timeline.fs,
        round(cfg.data.window_s * LOW_FS),
    )


def _rows_in_block(table: np.ndarray, block: int) -> tuple[tuple[int, int], ...]:
    rows = np.flatnonzero(table["block_id"] == block)
    return ((int(rows[0]), int(rows[-1]) + 1),)


def test_check_fold_passes_real_folds(five_seizures, cfg) -> None:
    _, blocks, train, stream = five_seizures
    for fold in make_folds(train, stream, blocks, buffer_s=600.0):
        _check(fold, five_seizures, cfg)


def test_check_fold_catches_planted_leaks(five_seizures, cfg) -> None:
    _, blocks, train, stream = five_seizures
    fold = make_folds(train, stream, blocks, buffer_s=0.0)[2]
    test_train_rows = _rows_in_block(train, fold.test_block)
    plants = {
        "outside blocks": replace(fold, train_rows=fold.train_rows + test_train_rows),
        "share rows": replace(fold, val_rows=fold.val_rows + fold.train_rows[:1]),
        "validation windows outside": replace(fold, val_blocks=(fold.test_block,)),
        "validation stream windows outside": replace(
            fold, val_stream_rows=_rows_in_block(stream, fold.test_block)
        ),
        "test stream rows outside": replace(
            fold, test_stream_rows=fold.test_stream_rows + _rows_in_block(stream, 0)
        ),
    }
    for message, planted in plants.items():
        with pytest.raises(LeakageError, match=message):
            _check(planted, five_seizures, cfg)


def test_check_fold_catches_a_leak_that_block_ids_hide(five_seizures, cfg) -> None:
    """A test-block window relabelled as training passes the block check; the samples don't."""
    _, blocks, train, stream = five_seizures
    fold = make_folds(train, stream, blocks, buffer_s=0.0)[2]
    row = int(np.flatnonzero(train["block_id"] == fold.test_block)[10])
    forged = train.copy()
    forged["block_id"][row] = fold.train_blocks[0]
    planted = replace(fold, train_rows=((row, row + 1), *fold.train_rows))
    with pytest.raises(LeakageError, match="shares samples with test block"):
        _check(planted, five_seizures, cfg, train=forged)


# -- the leakage property on random synthetic cases -------------------------------------


def _random_case(rng: np.random.Generator, make_timeline, fs: float):
    """3 to 8 files of 20 min to 4 h, back to back or with gaps of seconds to hours, some
    missing a channel, and 3 to 12 seizures. Every time is a whole second."""
    segments, t = [], 0.0
    for _ in range(int(rng.integers(3, 9))):
        length = 60.0 * int(rng.integers(20, 240))
        segments.append((t, length, bool(rng.random() < 0.85)))
        gaps = (0, int(rng.integers(1, 120)), int(rng.integers(600, 8 * 3600)))
        t += length + gaps[int(rng.integers(0, 3))]
    seizures = []
    for _ in range(int(rng.integers(3, 13))):
        start, length, _ = segments[int(rng.integers(0, len(segments)))]
        onset = start + int(rng.integers(0, int(length) - 200))
        seizures.append((float(onset), float(onset + int(rng.integers(5, 180)))))
    kept: list[tuple[float, float]] = []
    for onset, offset in sorted(seizures):
        if not kept or onset > kept[-1][1]:
            kept.append((onset, offset))
    return make_timeline(segments, kept, fs=fs)


def _random_params(rng: np.random.Generator, base: LabelParams) -> LabelParams:
    """Horizons drawn so that every cut rule (midpoint, span start, earlier offset) occurs."""
    return replace(
        base,
        sph_s=60.0 * int(rng.choice([0, 1, 5, 10])),
        sop_s=60.0 * int(rng.choice([5, 15, 25])),
        leading_gap_s=60.0 * int(rng.choice([5, 15, 30, 60])),
        interictal_margin_s=HOUR * float(rng.choice([0.5, 1.0, 4.0])),
    )


def _touching(table, rows, timeline, fs: float, width: int, lo: float, hi: float) -> np.ndarray:
    """Rows of ``table`` whose window holds a sample timed in ``[lo, hi)``, found by marking
    every sample of every file (prefix sums give each window's count)."""
    hits = []
    for seg_idx, segment in enumerate(timeline.segments):
        mine = rows[table["seg_idx"][rows] == seg_idx]
        if not mine.size:
            continue
        times = segment.start_s + np.arange(segment.n_samples) / fs
        marked = np.concatenate([[0], np.cumsum((times >= lo) & (times < hi))])
        first = table["start_sample"][mine]
        hits.append(mine[marked[first + width] > marked[first]])
    return np.concatenate(hits) if hits else np.zeros(0, dtype=np.int64)


def _wholly_inside(table: np.ndarray, blocks, ids) -> np.ndarray:
    mask = np.zeros(table.size, dtype=bool)
    for i in ids:
        mask |= (table["t_start"] >= blocks[i].start_s) & (table["t_end"] <= blocks[i].end_s)
    return mask


def _assert_fold_is_sound(fold, blocks, timeline, train, stream, width, buffer_s) -> None:
    n = len(blocks)
    test = blocks[fold.test_block]
    # The spec's fold layout, with validation on the latest other block (O2).
    if fold.scheme == "loso":
        assert fold.val_blocks == (max(set(range(n)) - {fold.test_block}),)
        assert set(fold.train_blocks) == set(range(n)) - {fold.test_block, *fold.val_blocks}
    else:
        assert (fold.test_block, fold.val_blocks, fold.train_blocks) == (
            n - 1,
            (n - 2,),
            tuple(range(n - 2)),
        )
    roles = {
        "training": (train, fold.train_rows, fold.train_blocks),
        "validation": (train, fold.val_rows, fold.val_blocks),
        "validation stream": (stream, fold.val_stream_rows, fold.val_blocks),
    }
    for role, (table, ranges, allowed) in roles.items():
        rows = rows_from_ranges(ranges)
        # The property: no training or validation window shares a sample with the test
        # block (R1, R2), nor with the boundary buffer around it.
        assert _touching(table, rows, timeline, LOW_FS, width, test.start_s, test.end_s).size == 0
        lo, hi = test.start_s - buffer_s, test.end_s + buffer_s
        assert _touching(table, rows, timeline, LOW_FS, width, lo, hi).size == 0, role
        # Nothing else is dropped: every window of the role's blocks outside the buffer is used.
        near = (table["t_end"] > lo) & (table["t_start"] < hi)
        expected = np.flatnonzero(_wholly_inside(table, blocks, allowed) & ~near)
        np.testing.assert_array_equal(rows, expected, err_msg=role)
    assert not np.intersect1d(
        rows_from_ranges(fold.train_rows), rows_from_ranges(fold.val_rows)
    ).size
    # The test block is evaluated whole, as a stream.
    test_rows = rows_from_ranges(fold.test_stream_rows)
    np.testing.assert_array_equal(
        test_rows, np.flatnonzero(_wholly_inside(stream, blocks, [fold.test_block]))
    )


def _cut_rules(blocks, seizures, p: LabelParams) -> list[str]:
    """Which rule placed each cut: the midpoint, the later span's start or the earlier offset."""
    rules = []
    for left, right in zip(blocks, blocks[1:], strict=False):
        earlier, later = seizures[left.seizure_id], seizures[right.seizure_id]
        if left.end_s == (earlier.offset_s + later.onset_s) / 2:
            rules.append("midpoint")
        elif left.end_s == later.onset_s - p.sph_s - p.sop_s:
            rules.append("span start")
        else:
            assert left.end_s == earlier.offset_s
            rules.append("earlier offset")
    return rules


def test_no_fold_leaks_on_random_cases(rng, make_timeline, cfg, params) -> None:
    window_params = _window_params(cfg, LOW_FS)
    width = window_params.window_samples
    buffers = (0.0, cfg.splits.boundary_buffer_min * 60.0)
    cases = folds_checked = windows_checked = 0
    rules: Counter[str] = Counter()
    for _ in range(50 * N_RANDOM_CASES):
        if cases == N_RANDOM_CASES:
            break
        timeline = _random_case(rng, make_timeline, LOW_FS)
        p = _random_params(rng, params)
        flags = seizure_labels(timeline, p)
        blocks = make_blocks(timeline.seizures, flags.scorable_ids, timeline.end_s, p)
        if len(blocks) < MIN_BLOCKS:
            continue
        cases += 1
        rules.update(_cut_rules(blocks, timeline.seizures, p))
        train, stream = build_windows(timeline, flags, p, window_params, blocks)
        starts = [s.start_s for s in timeline.segments]
        for buffer_s in buffers:
            for fold in make_folds(train, stream, blocks, buffer_s):
                check_fold(fold, train, stream, blocks, starts, LOW_FS, width)
                _assert_fold_is_sound(fold, blocks, timeline, train, stream, width, buffer_s)
                folds_checked += 1
                windows_checked += sum(
                    b - a for a, b in fold.train_rows + fold.val_rows + fold.val_stream_rows
                )
    assert cases == N_RANDOM_CASES
    assert folds_checked >= 2 * (MIN_BLOCKS + 1) * N_RANDOM_CASES
    assert windows_checked > 100_000
    assert set(rules) == {"midpoint", "span start", "earlier offset"}, rules
    print(f"{cases} cases, {folds_checked} folds, {windows_checked} windows, cuts {dict(rules)}")


def test_the_brute_force_reference_finds_planted_leaks(five_seizures, cfg) -> None:
    """The property is not vacuous: the sample-by-sample reference sees a planted leak."""
    timeline, blocks, train, stream = five_seizures
    width = round(cfg.data.window_s * LOW_FS)
    fold = make_folds(train, stream, blocks, buffer_s=0.0)[2]
    test = blocks[fold.test_block]
    clean = rows_from_ranges(fold.train_rows)
    assert _touching(train, clean, timeline, LOW_FS, width, test.start_s, test.end_s).size == 0
    straddler = int(
        np.flatnonzero((train["t_start"] < test.start_s) & (train["t_end"] > test.start_s))[0]
    )
    leaky = np.append(clean, straddler)  # one window that crosses into the test block
    found = _touching(train, leaky, timeline, LOW_FS, width, test.start_s, test.end_s)
    assert found.tolist() == [straddler]


def test_no_fold_leaks_at_the_configured_rate(rng, make_timeline, cfg, params) -> None:
    """Real-rate cases: check_fold plus an interval check on window times."""
    fs = float(cfg.data.fs)
    window_params = WindowParams.from_config(cfg)
    buffer_s = cfg.splits.boundary_buffer_min * 60.0
    cases = 0
    for _ in range(50 * N_REAL_RATE_CASES):
        if cases == N_REAL_RATE_CASES:
            break
        timeline = _random_case(rng, make_timeline, fs)
        flags = seizure_labels(timeline, params)
        blocks = make_blocks(timeline.seizures, flags.scorable_ids, timeline.end_s, params)
        if len(blocks) < MIN_BLOCKS:
            continue
        cases += 1
        train, stream = build_windows(timeline, flags, params, window_params, blocks)
        starts = [s.start_s for s in timeline.segments]
        for fold in make_folds(train, stream, blocks, buffer_s):
            check_fold(fold, train, stream, blocks, starts, fs, window_params.window_samples)
            test = blocks[fold.test_block]
            for table, ranges in (
                (train, fold.train_rows),
                (train, fold.val_rows),
                (stream, fold.val_stream_rows),
            ):
                rows = table[rows_from_ranges(ranges)]
                assert (
                    (rows["t_end"] <= test.start_s - buffer_s)
                    | (rows["t_start"] >= test.end_s + buffer_s)
                ).all()
    assert cases == N_REAL_RATE_CASES


# -- cross-patient folds (R6) -----------------------------------------------------------

ALL_CASES = [f"chb{i:02d}" for i in range(1, 25)]


def test_cross_patient_folds_hold_out_one_subject_at_a_time() -> None:
    folds = cross_patient_folds(["chb02", "chb21", "chb01"], [("chb01", "chb21")])
    assert folds == [
        {
            "name": "xp_chb01+chb21",
            "held_out": ["chb01", "chb21"],
            "test_cases": ["chb01", "chb21"],
            "train_cases": ["chb02"],
        },
        {
            "name": "xp_chb02",
            "held_out": ["chb02"],
            "test_cases": ["chb02"],
            "train_cases": ["chb01", "chb21"],
        },
    ]


def test_chb01_and_chb21_are_never_split(rng, cfg) -> None:
    groups = cfg.splits.same_subject_groups
    assert ("chb01", "chb21") in [tuple(sorted(g)) for g in groups]
    pair = {"chb01", "chb21"}
    for _ in range(300):
        included = rng.choice(ALL_CASES, size=int(rng.integers(1, 25)), replace=False).tolist()
        folds = cross_patient_folds(included, groups)
        tested = sorted(c for f in folds for c in f["test_cases"])
        assert tested == sorted(included)  # every included case is tested exactly once
        names = [f["name"] for f in folds]
        assert len(set(names)) == len(names)
        for fold in folds:
            train, held_out = set(fold["train_cases"]), set(fold["held_out"])
            assert train <= set(included)
            assert not held_out & train
            if held_out & pair:
                assert pair <= held_out  # held out together ...
                assert not pair & train  # ... so neither trains a model tested on the other
