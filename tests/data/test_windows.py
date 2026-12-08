"""Tests for seizure.data.windows on a synthetic timeline (SPEC.md, Task 1.6).

The windows use the configured lengths in seconds at a low sampling rate, so counts stay
small and every time is exact in binary floating point.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import numpy.lib.recfunctions as rfn
import pytest

from seizure.config import load_config
from seizure.data.labels import (
    EXCLUDED,
    INTERICTAL,
    PREICTAL,
    LabelParams,
    preictal_span,
    seizure_labels,
)
from seizure.data.splits import Block, assign_blocks
from seizure.data.windows import (
    EVAL_DTYPE,
    TRAIN_DTYPE,
    WindowParams,
    build_windows,
    load_windows,
    save_windows,
    window_starts,
)

FS = 4.0
HOUR = 3600.0
TAIL_S = 1001.0  # not a whole number of hops: the last second has no window


@pytest.fixture
def cfg(default_config_path: Path):
    return load_config(default_config_path)


@pytest.fixture
def label_params(cfg) -> LabelParams:
    return LabelParams.from_config(cfg)


@pytest.fixture
def window_params(cfg) -> WindowParams:
    """The configured window and hops, in seconds, at ``FS``."""
    return WindowParams(
        fs=FS,
        window_samples=round(cfg.data.window_s * FS),
        train_hop_samples=round(cfg.data.train_hop_s * FS),
        eval_hop_samples=round(cfg.data.eval_hop_s * FS),
    )


@pytest.fixture
def case(make_timeline, label_params: LabelParams):
    """Four files: interictal, missing a channel, one seizure, and a short interictal tail."""
    p = label_params
    assert p.interictal_margin_s > p.sph_s + p.sop_s + HOUR  # the layout below relies on it
    first_end = 6 * HOUR
    onset = first_end + p.interictal_margin_s + HOUR
    offset = onset + 60
    seizure_file = onset - p.sph_s - p.sop_s - HOUR
    tail = offset + p.interictal_margin_s + HOUR
    timeline = make_timeline(
        [
            (0.0, first_end),
            (first_end + 10, seizure_file - first_end - 20, False),
            (seizure_file, onset + HOUR - seizure_file),
            (tail, TAIL_S),
        ],
        [(onset, offset)],
        fs=FS,
    )
    flags = seizure_labels(timeline, p)
    assert flags.scorable == (True,)
    return timeline, flags


def test_window_params_come_from_the_config(cfg) -> None:
    p = WindowParams.from_config(cfg)
    assert p.fs == cfg.data.fs
    assert p.window_samples == round(cfg.data.window_s * cfg.data.fs)
    assert p.train_hop_samples == round(cfg.data.train_hop_s * cfg.data.fs)
    assert p.eval_hop_samples == round(cfg.data.eval_hop_s * cfg.data.fs)
    assert p.settle_samples == round(cfg.filter.settle_s * cfg.data.fs) == 7680


def test_settled_flags_the_filters_first_seconds_of_every_file(case, label_params, window_params):
    """Task 3.4: a window is unsettled when it starts less than settle_s after its file's
    start. At 2 s windows that is the first 15 eval and 30 train windows of a file."""
    timeline, flags = case
    settle_s = 30.0
    params = replace(window_params, settle_samples=round(settle_s * FS))
    train, stream = build_windows(timeline, flags, label_params, params, [])
    for table in (train, stream):
        seg_start = np.array([s.start_s for s in timeline.segments])[table["seg_idx"]]
        offset = table["t_start"] - seg_start
        np.testing.assert_array_equal(table["settled"], offset >= settle_s)
        assert (~table["settled"]).any() and table["settled"].any()
    per_file = np.bincount(stream["seg_idx"][~stream["settled"]], minlength=4)
    assert per_file.tolist() == [15, 0, 15, 15]
    # A window starting exactly settle_s in is settled.
    exact = stream[(stream["seg_idx"] == 0) & (stream["start_sample"] == round(settle_s * FS))]
    assert exact["settled"].all() and exact.size == 1
    # Without settling every window is settled.
    plain_train, plain_stream = build_windows(timeline, flags, label_params, window_params, [])
    assert plain_train["settled"].all() and plain_stream["settled"].all()
    for name in ("train", "stream"):
        a, b = (train, plain_train) if name == "train" else (stream, plain_stream)
        np.testing.assert_array_equal(a[["t_start", "label"]], b[["t_start", "label"]])


def test_window_starts() -> None:
    assert window_starts(10, 4, 2).tolist() == [0, 2, 4, 6]
    assert window_starts(9, 4, 2).tolist() == [0, 2, 4]
    assert window_starts(4, 4, 3).tolist() == [0]
    assert window_starts(3, 4, 1).size == 0
    for window, hop in ((0, 1), (4, 0), (-1, 1)):
        with pytest.raises(ValueError, match="positive"):
            window_starts(10, window, hop)


def test_tables_cover_usable_files_only_and_stay_inside_them(case, label_params, window_params):
    timeline, flags = case
    train, stream = build_windows(timeline, flags, label_params, window_params, [])
    assert train.dtype == TRAIN_DTYPE and stream.dtype == EVAL_DTYPE
    width = window_params.window_samples
    for table, hop in (
        (train, window_params.train_hop_samples),
        (stream, window_params.eval_hop_samples),
    ):
        assert 1 not in table["seg_idx"]  # the file missing a channel has no windows
        starts = np.array([s.start_s for s in timeline.segments])[table["seg_idx"]]
        lengths = np.array([s.n_samples for s in timeline.segments])[table["seg_idx"]]
        assert (table["start_sample"] % hop == 0).all()
        assert (table["start_sample"] + width <= lengths).all()  # never crosses a file end
        np.testing.assert_array_equal(table["t_start"], starts + table["start_sample"] / FS)
        np.testing.assert_array_equal(table["t_end"], table["t_start"] + width / FS)
        assert (np.diff(table["t_start"]) > 0).all()  # time order


def test_eval_stream_holds_every_window_in_time_order(case, label_params, window_params):
    timeline, flags = case
    _, stream = build_windows(timeline, flags, label_params, window_params, [])
    width, hop = window_params.window_samples, window_params.eval_hop_samples
    per_file = [
        window_starts(s.n_samples, width, hop).size if s.usable else 0 for s in timeline.segments
    ]
    assert stream.size == sum(per_file)
    assert np.bincount(stream["seg_idx"], minlength=4).tolist() == per_file
    tail_end = stream["t_end"][stream["seg_idx"] == 3][-1]
    assert timeline.seg_end(3) - window_params.eval_hop_samples / FS < tail_end
    assert tail_end < timeline.seg_end(3)  # the last partial window is dropped
    breaks = stream[stream["segment_break"]]
    assert breaks["seg_idx"].tolist() == [0, 2, 3]
    assert (breaks["start_sample"] == 0).all()


def test_labels_in_both_tables(case, label_params, window_params):
    timeline, flags = case
    train, stream = build_windows(timeline, flags, label_params, window_params, [])
    p = label_params
    lo, hi = preictal_span(timeline.seizures[0].onset_s, p)
    width_s = window_params.window_samples / FS
    eval_hop_s = window_params.eval_hop_samples / FS
    train_hop_s = window_params.train_hop_samples / FS

    for seg_idx in (0, 3):  # far from the seizure: interictal throughout
        assert (stream["label"][stream["seg_idx"] == seg_idx] == INTERICTAL).all()
    seizure_file = stream[stream["seg_idx"] == 2]
    inside = (seizure_file["t_start"] >= lo) & (seizure_file["t_end"] <= hi)
    assert inside.sum() == p.sop_s / eval_hop_s
    assert (seizure_file["label"][inside] == PREICTAL).all()
    assert (seizure_file["seizure_id"][inside] == 0).all()
    assert (seizure_file["label"][~inside] == EXCLUDED).all()
    assert (stream["seizure_id"][stream["label"] != PREICTAL] == -1).all()

    assert set(np.unique(train["label"])) == {INTERICTAL, PREICTAL}  # labelled windows only
    preictal_train = train[train["label"] == PREICTAL]
    assert preictal_train.size == (p.sop_s - width_s) / train_hop_s + 1
    assert (preictal_train["t_start"] >= lo).all() and (preictal_train["t_end"] <= hi).all()
    interictal_train = train[train["label"] == INTERICTAL]
    expected = sum(
        window_starts(
            timeline.segments[i].n_samples,
            window_params.window_samples,
            window_params.train_hop_samples,
        ).size
        for i in (0, 3)
    )
    assert interictal_train.size == expected


def test_windows_straddling_a_block_cut_belong_to_no_block(case, label_params, window_params):
    timeline, flags = case
    cut = 1000.5  # inside the first file, between hop positions
    blocks = [
        Block(0, 0.0, cut, seizure_id=0, onset_s=0.0),
        Block(1, cut, timeline.end_s, seizure_id=0, onset_s=0.0),
    ]
    train, stream = build_windows(timeline, flags, label_params, window_params, blocks)
    for table in (train, stream):
        np.testing.assert_array_equal(
            table["block_id"], assign_blocks(table["t_start"], table["t_end"], blocks)
        )
        straddle = (table["t_start"] < cut) & (table["t_end"] > cut)
        assert straddle.any()
        assert (table["block_id"][straddle] == -1).all()
        assert (table["block_id"][~straddle] >= 0).all()


def test_a_case_with_no_usable_file_has_empty_tables(make_timeline, label_params, window_params):
    timeline = make_timeline([(0.0, 600.0, False)], fs=FS)
    flags = seizure_labels(timeline, label_params)
    train, stream = build_windows(timeline, flags, label_params, window_params, [])
    assert train.size == 0 and train.dtype == TRAIN_DTYPE
    assert stream.size == 0 and stream.dtype == EVAL_DTYPE


def test_sampling_rate_must_match_the_timeline(case, label_params, window_params):
    timeline, flags = case
    wrong = WindowParams(256.0, 512, 256, 512)
    with pytest.raises(ValueError, match="differs from timeline fs"):
        build_windows(timeline, flags, label_params, wrong, [])


def test_window_tables_round_trip(case, label_params, window_params, tmp_path: Path):
    timeline, flags = case
    train, stream = build_windows(timeline, flags, label_params, window_params, [])
    path = tmp_path / "chb90" / "windows.npz"
    save_windows(path, train, stream)
    assert sorted(p.name for p in path.parent.iterdir()) == ["windows.npz"]  # no temporary left
    train_back, stream_back = load_windows(path)
    assert train_back.dtype == TRAIN_DTYPE and stream_back.dtype == EVAL_DTYPE
    np.testing.assert_array_equal(train_back, train)
    np.testing.assert_array_equal(stream_back, stream)


def test_tables_without_the_settled_flag_must_be_rebuilt(
    case, label_params, window_params, tmp_path
):
    """Tables written before Task 3.4 lack ``settled``: loading them says to rebuild."""
    timeline, flags = case
    train, stream = build_windows(timeline, flags, label_params, window_params, [])
    old_train = rfn.drop_fields(train, "settled", usemask=False)
    old_stream = rfn.drop_fields(stream, "settled", usemask=False)
    path = tmp_path / "windows.npz"
    np.savez(path, train_windows=old_train, eval_stream=old_stream)
    with pytest.raises(ValueError, match="make data"):
        load_windows(path)
