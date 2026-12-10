"""Tests for seizure.data.splits (SPEC.md, Task 1.7; R1, R2, R6).

The leakage property test (Phase 1, required test 2) runs here on seeded random
synthetic cases (docs/decisions.md, D15). For every fold it checks, sample by sample,
that no training or validation window holds a sample of the test block or of the
boundary buffer around it, and that no validation window shares a sample with a
training window. It also rebuilds every fold from the rules (D26) and compares.
``build-data`` runs :func:`check_fold` on every fold of every real included case as well.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from seizure.config import load_config
from seizure.data.labels import INTERICTAL, PREICTAL, LabelParams, preictal_span, seizure_labels
from seizure.data.splits import (
    MIN_BLOCKS,
    Block,
    Fold,
    LeakageError,
    SplitError,
    _shares_samples,
    _tail_count,
    assign_blocks,
    check_fold,
    cross_patient_folds,
    fold_class_counts,
    load_folds,
    make_blocks,
    make_folds,
    rows_from_ranges,
    save_folds,
    select_windows,
    tail_fold,
    training_stream_rows,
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
    """The configured window, hops and settling time, in seconds, at sampling rate ``fs``."""
    return WindowParams(
        fs=fs,
        window_samples=round(cfg.data.window_s * fs),
        train_hop_samples=round(cfg.data.train_hop_s * fs),
        eval_hop_samples=round(cfg.data.eval_hop_s * fs),
        settle_samples=round(cfg.filter.settle_s * fs),
    )


def _settled_by_time(table: np.ndarray, timeline, settle_s: float) -> np.ndarray:
    """Windows starting at least ``settle_s`` after their file's start, from times alone."""
    seg_start = np.array([s.start_s for s in timeline.segments])[table["seg_idx"]]
    return table["t_start"] - seg_start >= settle_s


def _seizures(*pairs: tuple[float, float]) -> list[Seizure]:
    return [Seizure("chb90_01.edf", float(a), float(b)) for a, b in pairs]


def _folds(train, stream, blocks, cfg, buffer_s: float = 0.0, fs: float = LOW_FS) -> list[Fold]:
    """``make_folds`` with the configured validation fraction and window length at ``fs``."""
    return make_folds(
        train,
        stream,
        blocks,
        buffer_s=buffer_s,
        val_fraction=cfg.splits.val_tail_fraction,
        window_samples=round(cfg.data.window_s * fs),
    )


def _single_rows(rows: np.ndarray) -> tuple[tuple[int, int], ...]:
    """Row ranges naming ``rows``, one range per row."""
    return tuple((int(r), int(r) + 1) for r in np.sort(rows))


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


def test_fold_structure(five_seizures, cfg) -> None:
    _, blocks, train, stream = five_seizures
    folds = _folds(train, stream, blocks, cfg)
    assert [f.name for f in folds] == [f"loso_{i:02d}" for i in range(5)] + ["chronological"]
    n_val = min(math.ceil(cfg.splits.val_tail_fraction * 4), 3)  # of four training seizures
    for i, fold in enumerate(folds[:5]):
        assert fold.scheme == "loso"
        assert fold.test_block == i
        others = tuple(b for b in range(5) if b != i)
        assert fold.train_blocks == others
        assert fold.val_seizures == others[-n_val:]  # block b holds seizure b here
        test_rows = rows_from_ranges(fold.test_stream_rows)
        np.testing.assert_array_equal(
            test_rows, np.flatnonzero((stream["block_id"] == i) & stream["settled"])
        )
    chrono = folds[-1]
    assert (chrono.scheme, chrono.test_block, chrono.train_blocks) == (
        "chronological",
        4,
        (0, 1, 2, 3),
    )
    assert replace(chrono, name="loso_04", scheme="loso") == folds[4]


def test_validation_is_the_last_part_of_each_class(five_seizures, cfg) -> None:
    """R2 per class (D26): the latest seizures, whole, and the latest interictal windows."""
    _, blocks, train, stream = five_seizures
    fraction = cfg.splits.val_tail_fraction
    for fold in _folds(train, stream, blocks, cfg):
        va_rows = rows_from_ranges(fold.val_rows)
        tr = train[rows_from_ranges(fold.train_rows)]
        va = train[va_rows]
        for table in (tr, va):
            assert set(np.unique(table["label"])) == {0, 1}  # both classes, both sets

        # Preictal: every window of the validation seizures validates, and they are latest.
        pool = (train["block_id"] >= 0) & (train["block_id"] != fold.test_block)
        pool &= train["settled"]
        val_seizures = np.isin(train["seizure_id"], fold.val_seizures)
        np.testing.assert_array_equal(
            va_rows[va["label"] == 1], np.flatnonzero(pool & (train["label"] == 1) & val_seizures)
        )
        assert tr["t_start"][tr["label"] == 1].max() < va["t_start"][va["label"] == 1].min()

        # Interictal: ceil(f * n) windows from the cut on, less the one that overlaps the
        # last training window; everything before the cut trains.
        n = int(np.count_nonzero(pool & (train["label"] == 0)))
        cut = fold.val_interictal_from_s
        n_train, n_val = (tr["label"] == 0).sum(), (va["label"] == 0).sum()
        assert n_train == n - math.ceil(fraction * n)
        assert n_val == math.ceil(fraction * n) - 1
        assert (tr["t_start"][tr["label"] == 0] < cut).all()
        assert (va["t_start"][va["label"] == 0] > cut).all()

        # The validation stream: the stream from the cut on, less the window at the cut
        # when it overlaps the last training window.
        after = (stream["block_id"] >= 0) & (stream["block_id"] != fold.test_block)
        after_rows = np.flatnonzero(after & (stream["t_start"] >= cut))
        vs_rows = rows_from_ranges(fold.val_stream_rows)
        assert np.isin(vs_rows, after_rows).all()
        missing = np.setdiff1d(after_rows, vs_rows)
        assert missing.size <= 1 and (stream["t_start"][missing] == cut).all()


def test_tail_count() -> None:
    assert [_tail_count(k, 0.25) for k in range(8)] == [0, 0, 1, 1, 1, 2, 2, 2]
    assert _tail_count(10, 0.3) == 3  # 0.3 * 10 is not exactly 3 in floating point
    assert _tail_count(2, 0.9) == 1  # training keeps at least one
    assert _tail_count(40_000, 0.25) == 10_000


def test_shares_samples_compares_sample_ranges_within_one_file() -> None:
    dtype = [("seg_idx", "<i4"), ("start_sample", "<i8")]
    # Windows of 4 samples: [start, start + 4).
    a = np.array([(0, 0), (0, 4), (0, 5), (0, 1000), (1, 0), (2, 100)], dtype=dtype)
    b = np.array([(0, 8), (1, 3), (2, 0)], dtype=dtype)
    # (0, 4) only touches (0, 8); (0, 5) shares sample 8; (0, 1000) and (1, 3) are in
    # different files; (1, 0) shares sample 3.
    assert _shares_samples(a, b, 4).tolist() == [False, False, True, False, True, False]
    assert _shares_samples(b, a, 4).tolist() == [True, True, False]
    assert not _shares_samples(a, b[:0], 4).any()
    assert _shares_samples(a[:0], b, 4).size == 0


def test_windows_straddling_a_cut_are_never_used(five_seizures, cfg) -> None:
    _, blocks, train, stream = five_seizures
    assert (train["block_id"] == -1).sum() >= 4 and (stream["block_id"] == -1).sum() >= 4
    for fold in _folds(train, stream, blocks, cfg):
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
    plain = _folds(train, stream, blocks, cfg)
    buffered = _folds(train, stream, blocks, cfg, buffer_s=buffer_s)
    for loose, tight in zip(plain, buffered, strict=True):
        test = blocks[tight.test_block]
        lo, hi = test.start_s - buffer_s, test.end_s + buffer_s
        assert _near(train, tight.train_rows, lo, hi) == 0
        assert _near(train, tight.val_rows, lo, hi) == 0
        assert _near(stream, tight.val_stream_rows, lo, hi) == 0
        # Without the buffer, the fold uses windows that the buffer drops.
        assert _near(train, loose.train_rows, lo, hi) + _near(train, loose.val_rows, lo, hi) > 0
        assert tight.test_stream_rows == loose.test_stream_rows  # the test block stays whole


def test_training_stream_rows_are_the_training_fold_of_the_stream(five_seizures, cfg) -> None:
    _, blocks, train, stream = five_seizures
    buffer_s = cfg.splits.boundary_buffer_min * 60.0
    for fold in _folds(train, stream, blocks, cfg, buffer_s=buffer_s):
        rows = training_stream_rows(fold, stream, blocks, buffer_s)
        test = blocks[fold.test_block]
        windows = stream[rows]
        # Every training block, nothing else, and nothing near the test block.
        assert set(np.unique(windows["block_id"]).tolist()) == set(fold.train_blocks)
        lo, hi = test.start_s - buffer_s, test.end_s + buffer_s
        assert _near(stream, _single_rows(rows), lo, hi) == 0
        test_preictal = (windows["label"] == PREICTAL) & (windows["seizure_id"] == test.seizure_id)
        assert not test_preictal.any()
        # The validation stream is the part of it from the interictal cut on.
        val = rows_from_ranges(fold.val_stream_rows)
        assert np.isin(val, rows).all()
        assert val.size < rows.size


def _near(table: np.ndarray, ranges, lo: float, hi: float) -> int:
    """How many windows named by ``ranges`` reach into ``[lo, hi)``."""
    windows = table[rows_from_ranges(ranges)]
    return int(np.count_nonzero((windows["t_end"] > lo) & (windows["t_start"] < hi)))


def test_folds_need_three_blocks_and_a_fraction_in_0_1(five_seizures, cfg) -> None:
    _, blocks, train, stream = five_seizures
    assert MIN_BLOCKS == 3
    with pytest.raises(SplitError, match="at least 3"):
        _folds(train, stream, blocks[:2], cfg)
    for fraction in (0.0, 1.0):
        with pytest.raises(SplitError, match="must lie in"):
            make_folds(train, stream, blocks, buffer_s=0.0, val_fraction=fraction, window_samples=4)


def test_fold_class_counts(five_seizures, cfg) -> None:
    _, blocks, train, stream = five_seizures
    fold = _folds(train, stream, blocks, cfg)[0]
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
    preictal = np.flatnonzero(
        (train["label"] == 1) & np.isin(train["seizure_id"], fold.val_seizures)
    )
    one_class = replace(fold, val_rows=_single_rows(preictal))
    assert fold_class_counts(one_class, train, stream)["val_interictal"] == 0


def test_rows_from_ranges() -> None:
    assert rows_from_ranges(((0, 3), (5, 7))).tolist() == [0, 1, 2, 5, 6]
    empty = rows_from_ranges(())
    assert empty.size == 0 and empty.dtype == np.int64


def test_folds_round_trip(five_seizures, cfg, tmp_path: Path) -> None:
    _, blocks, train, stream = five_seizures
    folds = _folds(train, stream, blocks, cfg, buffer_s=600.0)
    folds.append(replace(folds[0], name="no_interictal_tail", val_interictal_from_s=None))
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
    for fold in _folds(train, stream, blocks, cfg, buffer_s=600.0):
        _check(fold, five_seizures, cfg)


def test_check_fold_catches_planted_leaks(five_seizures, cfg) -> None:
    _, blocks, train, stream = five_seizures
    fold = _folds(train, stream, blocks, cfg)[2]
    assert fold.val_seizures == (4,)
    test_train_rows = _rows_in_block(train, fold.test_block)
    train_rows, val_rows = rows_from_ranges(fold.train_rows), rows_from_ranges(fold.val_rows)

    # The window at the interictal cut overlaps the last training window, so it was dropped.
    cut = fold.val_interictal_from_s
    cut_row = int(np.flatnonzero(train["t_start"] == cut)[0])
    assert cut_row not in train_rows and cut_row not in val_rows
    # A stream window inside the preictal span of seizure 0, which trains.
    first = train[(train["label"] == 1) & (train["seizure_id"] == 0)]
    span = (stream["t_start"] >= first["t_start"].min()) & (stream["t_end"] <= first["t_end"].max())
    span_row = int(np.flatnonzero(span)[0])
    # Seizure 0 validates and seizure 4 trains: the right sides, the wrong order.
    early = train_rows[(train["label"][train_rows] == 1) & (train["seizure_id"][train_rows] == 0)]
    late = val_rows[train["label"][val_rows] == 1]
    swapped = replace(
        fold,
        val_seizures=(0,),
        train_rows=_single_rows(np.union1d(np.setdiff1d(train_rows, early), late)),
        val_rows=_single_rows(np.union1d(np.setdiff1d(val_rows, late), early)),
    )

    plants = [
        (
            "training windows outside blocks",
            replace(fold, train_rows=fold.train_rows + test_train_rows),
        ),
        ("share rows", replace(fold, val_rows=fold.val_rows + fold.train_rows[:1])),
        (
            "validation windows outside blocks",
            replace(fold, val_rows=fold.val_rows + test_train_rows),
        ),
        (
            "validation stream windows outside",
            replace(fold, val_stream_rows=_rows_in_block(stream, fold.test_block)),
        ),
        (
            "validation windows share samples with training",
            replace(fold, val_rows=fold.val_rows + ((cut_row, cut_row + 1),)),
        ),
        (
            "validation stream windows share samples with training",
            replace(fold, val_stream_rows=fold.val_stream_rows + ((span_row, span_row + 1),)),
        ),
        ("wrong side of the split", replace(fold, val_seizures=())),
        ("wrong side of the split", replace(fold, val_seizures=(3, 4))),
        ("do not follow training", swapped),
        ("wrong side of the interictal cut", replace(fold, val_interictal_from_s=cut + HOUR)),
        ("wrong side of the interictal cut", replace(fold, val_interictal_from_s=cut - HOUR)),
        ("wrong side of the interictal cut", replace(fold, val_interictal_from_s=None)),
        (
            "test stream rows outside",
            replace(fold, test_stream_rows=fold.test_stream_rows + _rows_in_block(stream, 0)),
        ),
    ]
    for message, planted in plants:
        with pytest.raises(LeakageError, match=message):
            _check(planted, five_seizures, cfg)


def test_check_fold_catches_a_leak_that_block_ids_hide(five_seizures, cfg) -> None:
    """A test-block window relabelled as training passes the block check; the samples don't."""
    _, blocks, train, stream = five_seizures
    fold = _folds(train, stream, blocks, cfg)[2]
    row = int(np.flatnonzero(train["block_id"] == fold.test_block)[10])
    forged = train.copy()
    forged["block_id"][row] = fold.train_blocks[0]
    planted = replace(fold, train_rows=((row, row + 1), *fold.train_rows))
    with pytest.raises(LeakageError, match="shares samples with test block"):
        _check(planted, five_seizures, cfg, train=forged)


def test_unsettled_windows_are_in_no_fold(make_timeline, cfg, params) -> None:
    """Task 3.4 (D38): every file's first settle_s leaves every role of every fold, as a
    recording gap would. Six files, so most blocks hold file starts."""
    p = replace(params, interictal_margin_s=HOUR)
    files = [(3 * HOUR * k, 3 * HOUR - 60) for k in range(6)]
    onsets = [2 * HOUR + 3 * HOUR * k for k in range(5)]
    timeline = make_timeline(files, [(t, t + 61) for t in onsets], fs=LOW_FS)
    flags = seizure_labels(timeline, p)
    blocks = make_blocks(timeline.seizures, flags.scorable_ids, timeline.end_s, p)
    wp = _window_params(cfg, LOW_FS)
    train, stream = build_windows(timeline, flags, p, wp, blocks)
    assert (~stream["settled"]).sum() == 6 * 15  # the train table keeps labelled windows only
    assert (~train["settled"]).sum() > 0
    starts = [s.start_s for s in timeline.segments]
    buffer_s = cfg.splits.boundary_buffer_min * 60.0
    used = np.zeros(stream.size, dtype=bool)
    for fold in _folds(train, stream, blocks, cfg, buffer_s):
        check_fold(fold, train, stream, blocks, starts, LOW_FS, wp.window_samples)
        for table, ranges in (
            (train, fold.train_rows),
            (train, fold.val_rows),
            (stream, fold.val_stream_rows),
            (stream, fold.test_stream_rows),
            (stream, _single_rows(training_stream_rows(fold, stream, blocks, buffer_s))),
        ):
            assert table["settled"][rows_from_ranges(ranges)].all()
        used[rows_from_ranges(fold.test_stream_rows)] = True
    # The test streams cover every settled window inside a block, and nothing else.
    np.testing.assert_array_equal(used, stream["settled"] & (stream["block_id"] >= 0))


def test_check_fold_catches_an_unsettled_row(five_seizures, cfg) -> None:
    timeline, blocks, train, stream = five_seizures
    starts = [s.start_s for s in timeline.segments]
    width = round(cfg.data.window_s * LOW_FS)
    fold = _folds(train, stream, blocks, cfg)[1]  # block 0, holding the file start, trains
    unsettled = np.flatnonzero(~train["settled"])
    assert unsettled.size and (train["block_id"][unsettled] == 0).all()
    forged = replace(fold, train_rows=fold.train_rows + _single_rows(unsettled[:1]))
    with pytest.raises(SplitError, match="unsettled"):
        check_fold(forged, train, stream, blocks, starts, LOW_FS, width)
    test_fold = _folds(train, stream, blocks, cfg)[0]
    rows = rows_from_ranges(test_fold.test_stream_rows)
    first = int(np.flatnonzero(~stream["settled"])[0])
    forged = replace(test_fold, test_stream_rows=_single_rows(np.append(rows, first)))
    with pytest.raises(SplitError, match="every settled window"):
        check_fold(forged, train, stream, blocks, starts, LOW_FS, width)


def test_the_test_seizure_never_trains_even_outside_its_block(five_seizures, cfg) -> None:
    """Leave one seizure out: a window labelled preictal for the test seizure but lying in
    another block (possible when the leading gap is shorter than SPH + SOP) is dropped."""
    _, blocks, train, stream = five_seizures
    fold = _folds(train, stream, blocks, cfg)[2]
    rows = rows_from_ranges(fold.train_rows)
    row = int(rows[train["label"][rows] == 1][0])  # a preictal window of seizure 0
    forged = train.copy()
    forged["seizure_id"][row] = blocks[fold.test_block].seizure_id
    with pytest.raises(LeakageError, match="training windows are preictal for the test seizure"):
        _check(fold, five_seizures, cfg, train=forged)
    rebuilt = _folds(forged, stream, blocks, cfg)[2]
    assert row not in rows_from_ranges(rebuilt.train_rows)
    assert row not in rows_from_ranges(rebuilt.val_rows)
    _check(rebuilt, five_seizures, cfg, train=forged)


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


def _covered_by(table, rows, train, train_rows, timeline, width: int) -> np.ndarray:
    """Rows of ``table`` whose window shares a sample with a training window, found by
    marking every sample of every file that some window in ``train_rows`` covers."""
    hits = []
    for seg_idx, segment in enumerate(timeline.segments):
        mine = rows[table["seg_idx"][rows] == seg_idx]
        if not mine.size:
            continue
        starts = train["start_sample"][train_rows[train["seg_idx"][train_rows] == seg_idx]]
        delta = np.zeros(segment.n_samples + 1, dtype=np.int64)
        np.add.at(delta, starts, 1)
        np.add.at(delta, starts + width, -1)
        marked = np.concatenate([[0], np.cumsum(np.cumsum(delta)[:-1] > 0)])
        first = table["start_sample"][mine]
        hits.append(mine[marked[first + width] > marked[first]])
    return np.concatenate(hits) if hits else np.zeros(0, dtype=np.int64)


def _reference_fold(fold, blocks, timeline, train, stream, width, buffer_s, fraction, settle_s):
    """The fold's validation split and rows, rebuilt from the rules by other means: the
    training fold is every other block's settled windows outside the buffer, less the test
    seizure's preictal windows; validation is the latest ceil(f k) of its k seizures and
    the latest ceil(f n) of its n interictal windows (each leaving training at least
    one), and the stream from that interictal cut on, less every window that shares a
    sample with training (R2 per class, D26)."""
    test = blocks[fold.test_block]
    others = [b.id for b in blocks if b.id != fold.test_block]
    lo, hi = test.start_s - buffer_s, test.end_s + buffer_s

    def held_out(table):
        return (table["label"] == 1) & (table["seizure_id"] == test.seizure_id)

    def pool(table):
        near = (table["t_end"] > lo) & (table["t_start"] < hi)
        settled = _settled_by_time(table, timeline, settle_s)
        return _wholly_inside(table, blocks, others) & ~near & ~held_out(table) & settled

    def tail(k: int) -> int:
        return min(math.ceil(fraction * k), k - 1) if k > 1 else 0

    in_pool = pool(train)
    preictal = in_pool & (train["label"] == 1)
    by_onset = sorted(
        set(train["seizure_id"][preictal].tolist()), key=lambda s: timeline.seizures[s].onset_s
    )
    val_seizures = tuple(by_onset[len(by_onset) - tail(len(by_onset)) :])
    val_preictal = preictal & np.isin(train["seizure_id"], val_seizures)
    interictal = np.flatnonzero(in_pool & (train["label"] == 0))
    split = interictal.size - tail(interictal.size)
    cut = float(train["t_start"][interictal[split]]) if split < interictal.size else None

    train_rows = np.union1d(np.flatnonzero(preictal & ~val_preictal), interictal[:split])
    candidates = {
        "validation": (train, np.union1d(np.flatnonzero(val_preictal), interictal[split:])),
        "validation stream": (
            stream,
            np.flatnonzero(pool(stream) & (stream["t_start"] >= cut))
            if cut is not None
            else np.zeros(0, dtype=np.int64),
        ),
    }
    rows = {"training": train_rows}
    outside = _wholly_inside(train, blocks, others) & held_out(train)
    dropped = {"test seizure preictal": int(np.count_nonzero(outside))}
    for role, (table, wanted) in candidates.items():
        shared = _covered_by(table, wanted, train, train_rows, timeline, width)
        rows[role] = np.setdiff1d(wanted, shared)
        dropped[role] = shared.size
    return val_seizures, cut, rows, dropped


def _assert_fold_is_sound(
    fold, blocks, timeline, train, stream, width, buffer_s, fraction, settle_s
):
    """Check one fold sample by sample and against the rules; return how many windows the
    rules dropped: per validation role, those that share samples with training, and the
    test seizure's preictal windows outside its block."""
    test = blocks[fold.test_block]
    assert fold.train_blocks == tuple(b.id for b in blocks if b.id != fold.test_block)
    roles = {
        "training": (train, rows_from_ranges(fold.train_rows)),
        "validation": (train, rows_from_ranges(fold.val_rows)),
        "validation stream": (stream, rows_from_ranges(fold.val_stream_rows)),
    }
    lo, hi = test.start_s - buffer_s, test.end_s + buffer_s
    for role, (table, rows) in roles.items():
        # The property: no training or validation window shares a sample with the test
        # block (R1, R2), nor with the boundary buffer around it ...
        assert _touching(table, rows, timeline, LOW_FS, width, test.start_s, test.end_s).size == 0
        assert _touching(table, rows, timeline, LOW_FS, width, lo, hi).size == 0, role
    # ... and no validation window shares a sample with a training window.
    train_rows = roles["training"][1]
    for role in ("validation", "validation stream"):
        table, rows = roles[role]
        assert _covered_by(table, rows, train, train_rows, timeline, width).size == 0, role
    # The fold is what the rules give, rebuilt independently.
    val_seizures, cut, expected, dropped = _reference_fold(
        fold, blocks, timeline, train, stream, width, buffer_s, fraction, settle_s
    )
    assert (fold.val_seizures, fold.val_interictal_from_s) == (val_seizures, cut)
    for role, (_, rows) in roles.items():
        np.testing.assert_array_equal(rows, expected[role], err_msg=role)
    # The test block is evaluated whole, as a stream, less its unsettled windows.
    test_rows = rows_from_ranges(fold.test_stream_rows)
    settled = _settled_by_time(stream, timeline, settle_s)
    np.testing.assert_array_equal(
        test_rows, np.flatnonzero(_wholly_inside(stream, blocks, [fold.test_block]) & settled)
    )
    return dropped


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
    fraction = cfg.splits.val_tail_fraction
    buffers = (0.0, cfg.splits.boundary_buffer_min * 60.0)
    cases = folds_checked = windows_checked = 0
    rules: Counter[str] = Counter()
    dropped: Counter[str] = Counter()  # validation windows that shared samples with training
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
            folds = _folds(train, stream, blocks, cfg, buffer_s)
            n = len(blocks)
            assert [(f.scheme, f.test_block) for f in folds] == [
                *(("loso", i) for i in range(n)),
                ("chronological", n - 1),
            ]
            assert replace(folds[-1], name=folds[n - 1].name, scheme="loso") == folds[n - 1]
            for fold in folds:
                check_fold(fold, train, stream, blocks, starts, LOW_FS, width)
                dropped.update(
                    _assert_fold_is_sound(
                        fold,
                        blocks,
                        timeline,
                        train,
                        stream,
                        width,
                        buffer_s,
                        fraction,
                        cfg.filter.settle_s,
                    )
                )
                folds_checked += 1
                windows_checked += sum(
                    b - a for a, b in fold.train_rows + fold.val_rows + fold.val_stream_rows
                )
    assert cases == N_RANDOM_CASES
    assert folds_checked >= 2 * (MIN_BLOCKS + 1) * N_RANDOM_CASES
    assert windows_checked > 100_000
    assert set(rules) == {"midpoint", "span start", "earlier offset"}, rules
    assert min(dropped[k] for k in ("validation", "validation stream", "test seizure preictal")) > 0
    print(
        f"{cases} cases, {folds_checked} folds, {windows_checked} windows, cuts {dict(rules)}, "
        f"windows dropped {dict(dropped)}"
    )


def test_the_brute_force_references_find_planted_leaks(five_seizures, cfg) -> None:
    """The property is not vacuous: the sample-by-sample references see planted leaks."""
    timeline, blocks, train, stream = five_seizures
    width = round(cfg.data.window_s * LOW_FS)
    fold = _folds(train, stream, blocks, cfg)[2]
    test = blocks[fold.test_block]
    clean = rows_from_ranges(fold.train_rows)
    assert _touching(train, clean, timeline, LOW_FS, width, test.start_s, test.end_s).size == 0
    straddler = int(
        np.flatnonzero((train["t_start"] < test.start_s) & (train["t_end"] > test.start_s))[0]
    )
    leaky = np.append(clean, straddler)  # one window that crosses into the test block
    found = _touching(train, leaky, timeline, LOW_FS, width, test.start_s, test.end_s)
    assert found.tolist() == [straddler]
    # The window at the interictal cut overlaps the last training window.
    val = rows_from_ranges(fold.val_rows)
    assert _covered_by(train, val, train, clean, timeline, width).size == 0
    cut_row = int(np.flatnonzero(train["t_start"] == fold.val_interictal_from_s)[0])
    found = _covered_by(train, np.append(val, cut_row), train, clean, timeline, width)
    assert found.tolist() == [cut_row]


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
        for fold in _folds(train, stream, blocks, cfg, buffer_s, fs=fs):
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


# ------------------------------------------------------------------ Phase 6 folds


def _tail(train, stream, blocks, cfg, *, train_blocks, test, buffer_s=0.0) -> Fold:
    return tail_fold(
        "p6",
        "personal",
        train,
        stream,
        blocks,
        train_blocks=train_blocks,
        test=test,
        buffer_s=buffer_s,
        val_fraction=cfg.splits.val_tail_fraction,
        window_samples=round(cfg.data.window_s * LOW_FS),
    )


def test_a_tail_fold_with_every_block_and_no_test_block(five_seizures, cfg) -> None:
    """A cross-patient base model trains on all of a case: the D26 tail validates, nothing
    is buffered or tested."""
    _, blocks, train, stream = five_seizures
    fold = _tail(train, stream, blocks, cfg, train_blocks=range(5), test=None, buffer_s=600.0)
    assert fold == _tail(train, stream, blocks, cfg, train_blocks=range(5), test=None)  # no buffer
    assert (fold.test_block, fold.test_stream_rows) == (-1, ())
    assert fold.train_blocks == (0, 1, 2, 3, 4)
    used = np.union1d(rows_from_ranges(fold.train_rows), rows_from_ranges(fold.val_rows))
    pool = np.flatnonzero(select_windows(train, range(5), None, 0.0) & (train["label"] >= 0))
    assert np.isin(used, pool).all()
    assert pool.size - used.size <= 2  # validation windows that overlap training ones
    n_val = min(math.ceil(cfg.splits.val_tail_fraction * 5), 4)
    assert fold.val_seizures == (4, 3, 2, 1, 0)[:n_val][::-1]
    va = train[rows_from_ranges(fold.val_rows)]
    tr = train[rows_from_ranges(fold.train_rows)]
    late = va["t_start"][va["label"] == INTERICTAL].min()
    assert tr["t_start"][tr["label"] == INTERICTAL].max() < late


def test_the_reference_fold_trains_before_the_test_period(five_seizures, cfg) -> None:
    """``ps`` trains on blocks 0-1 and tests on block 2: every window it uses ends before
    the buffer ahead of block 2, and block 2 cannot also train."""
    _, blocks, train, stream = five_seizures
    buffer_s = cfg.splits.boundary_buffer_min * 60.0
    fold = _tail(train, stream, blocks, cfg, train_blocks=range(2), test=2, buffer_s=buffer_s)
    edge = blocks[2].start_s - buffer_s
    for table, ranges in (
        (train, fold.train_rows),
        (train, fold.val_rows),
        (stream, fold.val_stream_rows),
    ):
        windows = table[rows_from_ranges(ranges)]
        assert windows.size and np.all(windows["t_end"] <= edge)
        assert set(np.unique(windows["block_id"]).tolist()) <= {0, 1}
    test_rows = rows_from_ranges(fold.test_stream_rows)
    np.testing.assert_array_equal(
        test_rows, np.flatnonzero((stream["block_id"] == 2) & stream["settled"])
    )
    with pytest.raises(SplitError, match="cannot both train and test"):
        _tail(train, stream, blocks, cfg, train_blocks=range(3), test=2)
    # The fold draws on the selection the fine-tuning stages use.
    mask = select_windows(train, range(2), blocks[2], buffer_s) & (train["label"] >= 0)
    used = np.union1d(rows_from_ranges(fold.train_rows), rows_from_ranges(fold.val_rows))
    assert np.isin(used, np.flatnonzero(mask)).all()
    assert np.count_nonzero(mask) - used.size <= 2
