"""Tests for seizure.train.dataset (Task 4.1)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from seizure.data.splits import rows_from_ranges
from seizure.golden.filter_fixed import to_x8
from seizure.train.dataset import (
    CaseData,
    DatasetError,
    WindowDataset,
    fold_input_shifts,
    jitter_bounds,
    scale_y16,
)

CASE = "chb91"


@pytest.fixture(scope="module")
def data(filtered) -> CaseData:
    return CaseData(CASE, filtered.cfg)


def _fold(data: CaseData, name: str = "loso_01"):
    return data.fold(name)


def test_inputs_are_n4s_x8_of_the_filtered_cache(filtered, data) -> None:
    fold = _fold(data)
    ds = WindowDataset(CASE, fold, "val", filtered.cfg, data=data)
    shift = fold_input_shifts(filtered.cfg, CASE)[fold.name]
    assert ds.input_shift == shift
    x, y = ds.batch(np.arange(len(ds)))
    assert x.dtype == torch.float32 and x.shape == (len(ds), 4, 512)
    assert torch.equal(x, x.round()) and x.min() >= -128 and x.max() <= 127
    for i in (0, len(ds) // 2, len(ds) - 1):
        row = ds.rows[i]
        seg = int(ds.table["seg_idx"][row])
        start = int(ds.table["start_sample"][row])
        stem = data.timeline.segments[seg].stem
        y16 = np.load(Path(filtered.cfg.paths.interim) / CASE / "filt" / f"{stem}.npy")
        expected = to_x8(y16[:, start : start + 512], shift).astype(np.float32)
        assert np.array_equal(x[i].numpy(), expected)
        assert int(y[i]) == int(ds.table["label"][row])
    single, label = ds[3]
    assert torch.equal(single, x[3]) and label == int(y[3])


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_unsettled_and_unlabelled_windows_are_skipped(filtered, data, split) -> None:
    fold = _fold(data)
    ds = WindowDataset(CASE, fold, split, filtered.cfg, data=data)
    if split == "test":
        table, ranges = data.eval_stream, fold.test_stream_rows
    else:
        table = data.train_windows
        ranges = fold.train_rows if split == "train" else fold.val_rows
    rows = rows_from_ranges(ranges)
    keep = rows[(table["label"][rows] >= 0) & table["settled"][rows]]
    assert np.array_equal(ds.rows, keep)
    assert set(np.unique(ds.labels)) <= {0, 1}
    if split == "test":
        assert (table["label"][rows] < 0).any(), "the test block should hold unlabelled windows"


def test_shifts_come_from_the_filter_results(filtered) -> None:
    path = Path(filtered.cfg.paths.results) / "filter" / "results.json"
    stored = json.loads(path.read_text(encoding="utf-8"))["cases"][CASE]["folds"]
    assert fold_input_shifts(filtered.cfg, CASE) == {f["fold"]: f["input_shift"] for f in stored}


def test_augmentation_is_for_training_only(filtered, data) -> None:
    with pytest.raises(ValueError, match="training split only"):
        WindowDataset(CASE, "loso_01", "val", filtered.cfg, augment=True, data=data)
    with pytest.raises(ValueError, match="split"):
        WindowDataset(CASE, "loso_01", "holdout", filtered.cfg, data=data)


def test_augmented_windows_stay_inside_two_training_windows(filtered, data) -> None:
    # R1 and the label's allowed span: a moved window lies within the union of training
    # windows of the same label, so it shares no sample with validation or test windows.
    fold = _fold(data)
    cfg = filtered.cfg
    ds = WindowDataset(
        CASE, fold, "train", cfg, augment=True, data=data, rng=np.random.default_rng(7)
    )
    hop, width = cfg.data.train_hop_samples, cfg.data.window_samples
    t = cfg.train.augment.time_shift_samples
    assert ((ds.lo == 0) | (ds.lo == -t)).all() and ((ds.hi == 0) | (ds.hi == t)).all()
    assert (ds.hi > 0).mean() > 0.9  # most windows have a neighbour either side
    sel = ds.table[ds.rows]
    for i in np.flatnonzero(ds.hi > 0)[:200]:
        nxt = ds.table[ds.rows[i] + 1]
        assert nxt["seg_idx"] == sel["seg_idx"][i] and nxt["label"] == sel["label"][i]
        assert nxt["start_sample"] == sel["start_sample"][i] + hop
    # Recover each draw's shift from the data: the moved window equals some slice.
    rng = np.random.default_rng(11)
    index = rng.choice(len(ds), size=64, replace=False)
    ds.rng = np.random.default_rng(3)
    deltas = np.random.default_rng(3).integers(ds.lo[index], ds.hi[index], endpoint=True)
    factors = np.random.default_rng(3)
    factors.integers(ds.lo[index], ds.hi[index], endpoint=True)  # same draws, same order
    factor = factors.uniform(*cfg.train.augment.amplitude_scale, size=index.size)
    x, _ = ds.batch(index)
    for j, i in enumerate(index):
        start = int(sel["start_sample"][i]) + int(deltas[j])
        y16 = data.segment(int(sel["seg_idx"][i]))[:, start : start + width][None]
        expected = to_x8(scale_y16(np.asarray(y16), factor[j : j + 1]), ds.input_shift)
        assert np.array_equal(x[j].numpy(), expected[0].astype(np.float32))
    lo, hi = cfg.train.augment.amplitude_scale
    assert lo <= factor.min() and factor.max() <= hi


def test_jitter_bounds_follow_the_neighbouring_rows() -> None:
    dtype = [("seg_idx", "<i4"), ("start_sample", "<i8"), ("label", "i1"), ("seizure_id", "<i4")]
    table = np.array(
        [
            (0, 0, 0, -1),
            (0, 256, 0, -1),
            (0, 512, 1, 3),  # label changes: no move across
            (0, 768, 1, 3),
            (1, 1024, 1, 3),  # new segment
            (1, 1280, 1, 4),  # other seizure
            (1, 1536, 1, 4),
            (1, 2048, 1, 4),  # a gap of two hops
        ],
        dtype=dtype,
    )
    rows = np.array([0, 1, 2, 3, 4, 5, 7])  # row 6 not selected
    lo, hi = jitter_bounds(table, rows, 64, 256)
    assert hi.tolist() == [64, 0, 64, 0, 0, 0, 0]
    assert lo.tolist() == [0, -64, 0, -64, 0, 0, 0]
    with pytest.raises(ValueError, match="exceeds"):
        jitter_bounds(table, rows, 300, 256)
    assert jitter_bounds(table, rows, 0, 256)[1].tolist() == [0] * 7


def test_scale_rounds_half_up_and_saturates() -> None:
    y16 = np.array([[[1, -1, 3, 30000, -30000, 5]]], dtype=np.int16)
    out = scale_y16(y16, np.array([1.5]))
    assert out.tolist() == [[[2, -1, 5, 32767, -32768, 8]]]  # 1.5 → 2, -1.5 → -1, 7.5 → 8
    assert out.dtype == np.int16


def test_a_cache_from_other_coefficients_is_refused(filtered, tmp_path) -> None:
    cfg = filtered.cfg.model_copy(
        update={"filter": filtered.cfg.filter.model_copy(update={"notch_hz": 50.0})}
    )
    with pytest.raises(DatasetError, match="other coefficients"):
        CaseData(CASE, cfg)


def test_missing_shifts_are_explained(filtered, tmp_path) -> None:
    paths = filtered.cfg.paths.model_copy(update={"results": str(tmp_path)})
    cfg = filtered.cfg.model_copy(update={"paths": paths})
    with pytest.raises(DatasetError, match="filter-golden"):
        CaseData(CASE, cfg)
