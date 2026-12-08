"""Blocks, leave-one-seizure-out folds, validation blocks and cross-patient folds.

SPEC.md, Task 1.7, with R1 (no random splits), R2 (validation never touches the test
fold) and R6 (chb01 and chb21 stay together).

Blocks
    The N scorable leading seizures of a case, sorted by onset, cut the timeline into
    N contiguous blocks; block i holds seizure i. Each cut lies at the midpoint between
    one seizure's offset and the next one's onset, but never later than the start of the
    next seizure's preictal span ``onset - sph - sop`` and never earlier than the earlier
    seizure's offset. A preictal span therefore never crosses into the previous block.

Windows and blocks
    A window belongs to a block only if it lies wholly inside it. The few windows that
    straddle a cut belong to no block (``block_id = -1``) and are never used in a fold.

Folds
    LOSO fold i tests on block i, all of it, as an evaluation stream. It validates on the
    block whose leading seizure is latest among the others (decision O2) and trains on
    the remaining blocks' labelled windows. The chronological fold trains on blocks
    1…N-2, validates on block N-1 and tests on block N; it coincides with the last LOSO
    fold. Training and validation windows within ``splits.boundary_buffer_min`` of a
    test-block edge are dropped.

Rows
    Folds name their windows as ``[start, stop)`` row ranges into the ``train_windows``
    and ``eval_stream`` tables of ``windows.npz``. Both tables are in time order, so a
    block is one run of rows. A sub-stream (validation or test) restarts its smoothing
    wherever the stream's ``segment_break`` flag is set or its row ranges jump.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from seizure.data.labels import INTERICTAL, PREICTAL, LabelParams
from seizure.data.timeline import Seizure

__all__ = [
    "MIN_BLOCKS",
    "Block",
    "Fold",
    "LeakageError",
    "SplitError",
    "assign_blocks",
    "check_fold",
    "cross_patient_folds",
    "fold_class_counts",
    "load_folds",
    "make_blocks",
    "make_folds",
    "rows_from_ranges",
    "save_folds",
]

#: LOSO needs a test block, a validation block and at least one training block.
MIN_BLOCKS = 3
FOLDS_VERSION = 1

Ranges = tuple[tuple[int, int], ...]


class SplitError(ValueError):
    """Folds cannot be built for this case."""


class LeakageError(AssertionError):
    """A fold shares samples between its training/validation windows and its test block."""


@dataclass(frozen=True)
class Block:
    id: int
    start_s: float
    end_s: float
    seizure_id: int  # index into Timeline.seizures
    onset_s: float


@dataclass(frozen=True)
class Fold:
    name: str
    scheme: str  # "loso" or "chronological"
    test_block: int
    val_blocks: tuple[int, ...]
    train_blocks: tuple[int, ...]
    train_rows: Ranges  # into train_windows
    val_rows: Ranges  # into train_windows
    val_stream_rows: Ranges  # into eval_stream
    test_stream_rows: Ranges  # into eval_stream


def make_blocks(
    seizures: Sequence[Seizure],
    scorable_ids: Iterable[int],
    end_s: float,
    params: LabelParams,
) -> list[Block]:
    """Cut ``[0, end_s)`` into one block per scorable leading seizure."""
    ids = sorted(scorable_ids, key=lambda i: (seizures[i].onset_s, i))
    if not ids:
        return []
    cuts = []
    for a, b in zip(ids, ids[1:], strict=False):
        earlier, later = seizures[a], seizures[b]
        midpoint = (earlier.offset_s + later.onset_s) / 2.0
        latest = later.onset_s - params.sph_s - params.sop_s
        cuts.append(max(earlier.offset_s, min(midpoint, latest)))
    edges = [0.0, *cuts, float(end_s)]
    if any(b < a for a, b in zip(edges, edges[1:], strict=False)):
        raise SplitError(f"block edges are not increasing: {edges}")
    return [
        Block(k, edges[k], edges[k + 1], seizure_id=i, onset_s=seizures[i].onset_s)
        for k, i in enumerate(ids)
    ]


def assign_blocks(t_start: np.ndarray, t_end: np.ndarray, blocks: Sequence[Block]) -> np.ndarray:
    """Block of each window ``[t_start, t_end)``: the block that wholly contains it, else -1."""
    t_start = np.asarray(t_start, dtype=np.float64)
    t_end = np.asarray(t_end, dtype=np.float64)
    out = np.full(t_start.shape, -1, dtype=np.int32)
    if not blocks:
        return out
    starts = np.array([b.start_s for b in blocks])
    ends = np.array([b.end_s for b in blocks])
    index = np.searchsorted(starts, t_start, side="right") - 1
    valid = index >= 0
    clipped = np.clip(index, 0, len(blocks) - 1)
    inside = valid & (t_start >= starts[clipped]) & (t_end <= ends[clipped])
    out[inside] = clipped[inside]
    return out


def make_folds(
    train_windows: np.ndarray,
    eval_stream: np.ndarray,
    blocks: Sequence[Block],
    buffer_s: float,
) -> list[Fold]:
    """LOSO folds 0…N-1, then the chronological fold."""
    n = len(blocks)
    if n < MIN_BLOCKS:
        raise SplitError(f"folds need at least {MIN_BLOCKS} scorable leading seizures, got {n}")
    plans = []
    for i in range(n):
        val = n - 1 if i != n - 1 else n - 2
        train = tuple(b for b in range(n) if b not in (i, val))
        plans.append((f"loso_{i:02d}", "loso", i, (val,), train))
    plans.append(("chronological", "chronological", n - 1, (n - 2,), tuple(range(n - 2))))
    folds = []
    for name, scheme, test, val, train in plans:
        test_block = blocks[test]
        folds.append(
            Fold(
                name=name,
                scheme=scheme,
                test_block=test,
                val_blocks=val,
                train_blocks=train,
                train_rows=_ranges(_select(train_windows, train, test_block, buffer_s)),
                val_rows=_ranges(_select(train_windows, val, test_block, buffer_s)),
                val_stream_rows=_ranges(_select(eval_stream, val, test_block, buffer_s)),
                test_stream_rows=_ranges(eval_stream["block_id"] == test),
            )
        )
    return folds


def fold_class_counts(
    fold: Fold, train_windows: np.ndarray, eval_stream: np.ndarray
) -> dict[str, int]:
    """Preictal and interictal windows in a fold's training and validation sets, and the
    interictal windows of its validation stream."""
    train = train_windows["label"][rows_from_ranges(fold.train_rows)]
    val = train_windows["label"][rows_from_ranges(fold.val_rows)]
    stream = eval_stream["label"][rows_from_ranges(fold.val_stream_rows)]
    return {
        "train_preictal": int(np.count_nonzero(train == PREICTAL)),
        "train_interictal": int(np.count_nonzero(train == INTERICTAL)),
        "val_preictal": int(np.count_nonzero(val == PREICTAL)),
        "val_interictal": int(np.count_nonzero(val == INTERICTAL)),
        "val_stream_interictal": int(np.count_nonzero(stream == INTERICTAL)),
    }


def rows_from_ranges(ranges: Ranges) -> np.ndarray:
    """Row indices named by ``[start, stop)`` ranges."""
    if not ranges:
        return np.zeros(0, dtype=np.int64)
    return np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in ranges])


def check_fold(
    fold: Fold,
    train_windows: np.ndarray,
    eval_stream: np.ndarray,
    blocks: Sequence[Block],
    segment_starts: Sequence[float],
    fs: float,
    window_samples: int,
) -> None:
    """Raise :class:`LeakageError` if the fold leaks (R1, R2).

    Checks that no training or validation window (labelled windows and the validation
    stream) shares a sample with the test block, that every window sits in the blocks
    its role allows, that training and validation rows are disjoint, and that the test
    stream lies inside the test block. Sample ``k`` of segment ``j`` is at time
    ``segment_starts[j] + k / fs``; the test block holds every sample whose time falls in
    ``[start_s, end_s)``.
    """
    test = blocks[fold.test_block]
    seg_start = np.asarray(segment_starts, dtype=np.float64)
    train_idx = rows_from_ranges(fold.train_rows)
    val_idx = rows_from_ranges(fold.val_rows)
    if np.intersect1d(train_idx, val_idx).size:
        raise LeakageError(f"{fold.name}: training and validation share rows")
    for role, table, rows, allowed in (
        ("training", train_windows, train_idx, fold.train_blocks),
        ("validation", train_windows, val_idx, fold.val_blocks),
        ("validation stream", eval_stream, rows_from_ranges(fold.val_stream_rows), fold.val_blocks),
    ):
        picked = table[rows]
        if fold.test_block in allowed or not np.all(np.isin(picked["block_id"], allowed)):
            raise LeakageError(f"{fold.name}: {role} windows outside blocks {allowed}")
        seg = picked["seg_idx"]
        k0 = np.ceil((test.start_s - seg_start[seg]) * fs)
        k1 = np.ceil((test.end_s - seg_start[seg]) * fs)
        first = picked["start_sample"].astype(np.float64)
        shared = (first < k1) & (first + window_samples > k0)
        if np.any(shared):
            bad = picked[shared][0]
            raise LeakageError(
                f"{fold.name}: {role} window at segment {bad['seg_idx']} sample "
                f"{bad['start_sample']} shares samples with test block {test.id}"
            )
    test_rows = eval_stream[rows_from_ranges(fold.test_stream_rows)]
    if not np.all(test_rows["block_id"] == test.id):
        raise LeakageError(f"{fold.name}: test stream rows outside block {test.id}")
    if np.any(test_rows["t_start"] < test.start_s) or np.any(test_rows["t_end"] > test.end_s):
        raise LeakageError(f"{fold.name}: test stream extends beyond block {test.id}")


def cross_patient_folds(
    included: Sequence[str], same_subject_groups: Sequence[Sequence[str]]
) -> list[dict]:
    """One fold per subject: hold out the subject's cases, train on every other included case.

    Cases in one ``same_subject_groups`` entry are one subject (R6), so they are held out
    together and never train a model that is tested on the other.
    """
    subject: dict[str, tuple[str, ...]] = {}
    for group in same_subject_groups:
        for case in group:
            subject[case] = tuple(sorted(group))
    included_sorted = sorted(set(included))
    folds, seen = [], set()
    for case in included_sorted:
        held_out = subject.get(case, (case,))
        if held_out in seen:
            continue
        seen.add(held_out)
        folds.append(
            {
                "name": "xp_" + "+".join(held_out),
                "held_out": list(held_out),
                "test_cases": [c for c in held_out if c in included_sorted],
                "train_cases": [c for c in included_sorted if c not in held_out],
            }
        )
    return folds


def save_folds(
    path: Path,
    case: str,
    blocks: Sequence[Block],
    folds: Sequence[Fold],
    meta: Mapping[str, object],
) -> None:
    data = {
        "version": FOLDS_VERSION,
        "case": case,
        **meta,
        "blocks": [asdict(b) for b in blocks],
        "folds": [_fold_dict(f) for f in folds],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_folds(path: Path) -> tuple[list[Block], list[Fold], dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("version") != FOLDS_VERSION:
        raise SplitError(f"{path}: folds version {data.get('version')} is not {FOLDS_VERSION}")
    blocks = [Block(**b) for b in data.pop("blocks")]
    folds = [
        Fold(
            name=f["name"],
            scheme=f["scheme"],
            test_block=f["test_block"],
            val_blocks=tuple(f["val_blocks"]),
            train_blocks=tuple(f["train_blocks"]),
            train_rows=_as_ranges(f["train_rows"]),
            val_rows=_as_ranges(f["val_rows"]),
            val_stream_rows=_as_ranges(f["val_stream_rows"]),
            test_stream_rows=_as_ranges(f["test_stream_rows"]),
        )
        for f in data.pop("folds")
    ]
    return blocks, folds, data


def _select(table: np.ndarray, allowed: Sequence[int], test: Block, buffer_s: float) -> np.ndarray:
    in_blocks = np.isin(table["block_id"], np.asarray(allowed, dtype=np.int32))
    near_test = (table["t_end"] > test.start_s - buffer_s) & (
        table["t_start"] < test.end_s + buffer_s
    )
    return in_blocks & ~near_test


def _ranges(mask: np.ndarray) -> Ranges:
    """``[start, stop)`` runs of True in a boolean mask."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return ()
    padded = np.concatenate([[False], mask, [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    return tuple((int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True))


def _as_ranges(items: Iterable[Sequence[int]]) -> Ranges:
    return tuple((int(a), int(b)) for a, b in items)


def _fold_dict(fold: Fold) -> dict:
    data = asdict(fold)
    for key in ("train_rows", "val_rows", "val_stream_rows", "test_stream_rows"):
        data[key] = [list(r) for r in data[key]]
    data["n_train"] = _count(fold.train_rows)
    data["n_val"] = _count(fold.val_rows)
    data["n_val_stream"] = _count(fold.val_stream_rows)
    data["n_test_stream"] = _count(fold.test_stream_rows)
    return data


def _count(ranges: Ranges) -> int:
    return sum(b - a for a, b in ranges)
