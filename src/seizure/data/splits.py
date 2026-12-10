"""Blocks, leave-one-seizure-out folds, validation tails and cross-patient folds.

SPEC.md, Task 1.7, with R1 (no random splits), R2 (validation is the last 25% by time
of each training fold and never touches the test fold) and R6 (chb01 and chb21 stay
together). Decision D26 in ``docs/decisions.md`` sets the validation rule.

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
    LOSO fold i tests on block i, all of its settled windows, as an evaluation stream.
    Its training fold is the settled labelled windows of every other block, less those
    within
    ``splits.boundary_buffer_min`` of a test-block edge and any that are preictal for
    the test seizure (they lie outside its block only when the leading gap is shorter
    than SPH + SOP). The chronological fold tests on the last block, so it coincides
    with the last LOSO fold. Unsettled windows, in the filter's first ``settle_s`` after
    a segment start, are in no fold at all (Task 3.4, decision D38).

Validation tails
    Validation is the last ``splits.val_tail_fraction`` (by time) of each class in the
    training fold, so it holds both classes whenever the training fold does:

    - preictal: the latest ``ceil(f * k)`` of the fold's k seizures, each with all of its
      windows, leaving training at least one seizure;
    - interictal: the latest ``ceil(f * n)`` of the fold's n interictal windows, leaving
      training at least one. The start of the first of them is the interictal cut.

    The validation stream is the fold's evaluation stream from the interictal cut on.
    Validation windows, labelled or stream, that share a sample with a training window
    are dropped, so validation never overlaps training.

Rows
    Folds name their windows as ``[start, stop)`` row ranges into the ``train_windows``
    and ``eval_stream`` tables of ``windows.npz``. Both tables are in time order, so a
    block is one run of rows. A sub-stream (validation or test) restarts its smoothing
    wherever the stream's ``segment_break`` flag is set or its row ranges jump.
"""

from __future__ import annotations

import json
import math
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
    "select_windows",
    "tail_fold",
    "training_stream_rows",
]

#: LOSO needs a test seizure, a validation seizure and at least one training seizure.
MIN_BLOCKS = 3
FOLDS_VERSION = 2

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
    train_blocks: tuple[int, ...]  # the training fold: every other block
    val_seizures: tuple[int, ...]  # Timeline.seizures ids whose preictal windows validate
    val_interictal_from_s: float | None  # the interictal cut; None when nothing validates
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
    *,
    buffer_s: float,
    val_fraction: float,
    window_samples: int,
) -> list[Fold]:
    """LOSO folds 0…N-1, then the chronological fold.

    ``buffer_s`` is ``splits.boundary_buffer_min`` in seconds, ``val_fraction`` is
    ``splits.val_tail_fraction`` and ``window_samples`` is the window length of both
    tables.
    """
    n = len(blocks)
    if n < MIN_BLOCKS:
        raise SplitError(f"folds need at least {MIN_BLOCKS} scorable leading seizures, got {n}")
    if not 0.0 < val_fraction < 1.0:
        raise SplitError(f"the validation fraction must lie in (0, 1), got {val_fraction}")
    plans = [(f"loso_{i:02d}", "loso", i) for i in range(n)]
    plans.append(("chronological", "chronological", n - 1))
    return [
        _make_fold(
            name,
            scheme,
            test,
            train_windows,
            eval_stream,
            blocks,
            buffer_s,
            val_fraction,
            window_samples,
        )
        for name, scheme, test in plans
    ]


def _make_fold(
    name: str,
    scheme: str,
    test: int,
    train_windows: np.ndarray,
    eval_stream: np.ndarray,
    blocks: Sequence[Block],
    buffer_s: float,
    fraction: float,
    window_samples: int,
) -> Fold:
    others = tuple(b.id for b in blocks if b.id != test)
    return tail_fold(
        name,
        scheme,
        train_windows,
        eval_stream,
        blocks,
        train_blocks=others,
        test=test,
        buffer_s=buffer_s,
        val_fraction=fraction,
        window_samples=window_samples,
    )


def tail_fold(
    name: str,
    scheme: str,
    train_windows: np.ndarray,
    eval_stream: np.ndarray,
    blocks: Sequence[Block],
    *,
    train_blocks: Sequence[int],
    test: int | None,
    buffer_s: float,
    val_fraction: float,
    window_samples: int,
) -> Fold:
    """A fold that trains on ``train_blocks`` and tests on block ``test``, with the
    validation tail of D26 (see the module docstring).

    LOSO and chronological folds train on every block but the test block. Phase 6 trains
    on the blocks before the test period (the ``ps`` reference) and, for a cross-patient
    base model, on all of a training case's blocks with no test block (``test=None``:
    no buffer, ``test_block = -1`` and no test rows).
    """
    test_block = None if test is None else blocks[test]
    train_blocks = tuple(int(b) for b in train_blocks)
    if test is not None and test in train_blocks:
        raise SplitError(f"{name}: block {test} cannot both train and test")
    pool = _select(train_windows, train_blocks, test_block, buffer_s)
    label = train_windows["label"]
    fraction = val_fraction

    # Preictal: the latest seizures validate, each with all of its windows.
    preictal = pool & (label == PREICTAL)
    present = set(np.unique(train_windows["seizure_id"][preictal]).tolist())
    seizures = [b.seizure_id for b in blocks if b.id in train_blocks and b.seizure_id in present]
    val_seizures = tuple(seizures[len(seizures) - _tail_count(len(seizures), fraction) :])
    val_preictal = preictal & np.isin(
        train_windows["seizure_id"], np.asarray(val_seizures, dtype=np.int64)
    )

    # Interictal: the latest windows validate and the earlier ones train.
    interictal = pool & (label == INTERICTAL)
    rows = np.flatnonzero(interictal)
    n_val = _tail_count(rows.size, fraction)
    cut = float(train_windows["t_start"][rows[rows.size - n_val]]) if n_val else None
    late = train_windows["t_start"] >= (np.inf if cut is None else cut)
    train_mask = (preictal & ~val_preictal) | (interictal & ~late)
    val_mask = val_preictal | (interictal & late)

    # The validation stream runs from the interictal cut on.
    stream_mask = _select(eval_stream, train_blocks, test_block, buffer_s)
    stream_mask &= eval_stream["t_start"] >= (np.inf if cut is None else cut)

    # Validation never shares a sample with training.
    training = train_windows[train_mask]
    val_mask[val_mask] = ~_shares_samples(train_windows[val_mask], training, window_samples)
    stream_mask[stream_mask] = ~_shares_samples(eval_stream[stream_mask], training, window_samples)

    if test is None:
        test_rows: Ranges = ()
    else:
        test_rows = _ranges((eval_stream["block_id"] == test) & eval_stream["settled"])
    return Fold(
        name=name,
        scheme=scheme,
        test_block=-1 if test is None else test,
        train_blocks=train_blocks,
        val_seizures=val_seizures,
        val_interictal_from_s=cut,
        train_rows=_ranges(train_mask),
        val_rows=_ranges(val_mask),
        val_stream_rows=_ranges(stream_mask),
        test_stream_rows=test_rows,
    )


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


def training_stream_rows(
    fold: Fold, eval_stream: np.ndarray, blocks: Sequence[Block], buffer_s: float
) -> np.ndarray:
    """Rows of ``eval_stream`` in the fold's training fold.

    That is the stream of the training blocks, less windows within ``buffer_s`` of the
    test block and any window preictal for the test seizure: the same selection as the
    fold's training and validation windows. Task 2.1 chooses the threshold on its
    interictal windows when validation holds too little interictal time.
    """
    test = next(b for b in blocks if b.id == fold.test_block)
    return np.flatnonzero(_select(eval_stream, fold.train_blocks, test, buffer_s))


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
    """Raise :class:`LeakageError` if the fold leaks or breaks its validation rule (R1, R2).

    Checks that no training or validation window (labelled windows and the validation
    stream) shares a sample with the test block, that every window sits in the training
    fold's blocks and none is preictal for the test seizure, that training and
    validation rows are disjoint and share no sample, that validation is the later part
    of each class (its preictal windows follow the training ones; its interictal windows
    start at or after the cut, the training ones before it), and that the test stream
    is every settled window of the test block. Raises :class:`SplitError` if any row is
    unsettled (Task 3.4). Sample ``k`` of segment ``j`` is at time
    ``segment_starts[j] + k / fs``; the test block holds every sample whose time falls in
    ``[start_s, end_s)``.
    """
    test = blocks[fold.test_block]
    seg_start = np.asarray(segment_starts, dtype=np.float64)
    train_idx = rows_from_ranges(fold.train_rows)
    val_idx = rows_from_ranges(fold.val_rows)
    stream_idx = rows_from_ranges(fold.val_stream_rows)
    if np.intersect1d(train_idx, val_idx).size:
        raise LeakageError(f"{fold.name}: training and validation share rows")
    allowed = fold.train_blocks
    for role, table, rows in (
        ("training", train_windows, train_idx),
        ("validation", train_windows, val_idx),
        ("validation stream", eval_stream, stream_idx),
    ):
        picked = table[rows]
        if fold.test_block in allowed or not np.all(np.isin(picked["block_id"], allowed)):
            raise LeakageError(f"{fold.name}: {role} windows outside blocks {allowed}")
        if np.any((picked["label"] == PREICTAL) & (picked["seizure_id"] == test.seizure_id)):
            raise LeakageError(f"{fold.name}: {role} windows are preictal for the test seizure")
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
    training, validation, stream = (
        train_windows[train_idx],
        train_windows[val_idx],
        eval_stream[stream_idx],
    )
    for role, picked in (("validation", validation), ("validation stream", stream)):
        if np.any(_shares_samples(picked, training, window_samples)):
            raise LeakageError(f"{fold.name}: {role} windows share samples with training windows")
    _check_validation_tail(fold, training, validation, stream)
    test_idx = rows_from_ranges(fold.test_stream_rows)
    test_rows = eval_stream[test_idx]
    if not np.all(test_rows["block_id"] == test.id):
        raise LeakageError(f"{fold.name}: test stream rows outside block {test.id}")
    expected = np.flatnonzero((eval_stream["block_id"] == test.id) & eval_stream["settled"])
    if not np.array_equal(test_idx, expected):
        raise SplitError(
            f"{fold.name}: the test stream is not every settled window of block {test.id}"
        )
    for role, table, rows in (
        ("training", train_windows, train_idx),
        ("validation", train_windows, val_idx),
        ("validation stream", eval_stream, stream_idx),
        ("test stream", eval_stream, test_idx),
    ):
        if not np.all(table["settled"][rows]):
            raise SplitError(f"{fold.name}: {role} rows include unsettled windows (Task 3.4)")
    if np.any(test_rows["t_start"] < test.start_s) or np.any(test_rows["t_end"] > test.end_s):
        raise LeakageError(f"{fold.name}: test stream extends beyond block {test.id}")


def _check_validation_tail(
    fold: Fold, training: np.ndarray, validation: np.ndarray, stream: np.ndarray
) -> None:
    """Validation is the later part of each class (R2): see :func:`check_fold`."""
    val_ids = set(fold.val_seizures)
    train_pre = training[training["label"] == PREICTAL]
    val_pre = validation[validation["label"] == PREICTAL]
    if (
        val_ids & set(train_pre["seizure_id"].tolist())
        or not set(val_pre["seizure_id"].tolist()) <= val_ids
    ):
        raise LeakageError(f"{fold.name}: preictal windows on the wrong side of the split")
    if train_pre.size and val_pre.size and train_pre["t_start"].max() >= val_pre["t_start"].min():
        raise LeakageError(f"{fold.name}: validation preictal windows do not follow training")
    cut = np.inf if fold.val_interictal_from_s is None else fold.val_interictal_from_s
    if (
        np.any(training["t_start"][training["label"] == INTERICTAL] >= cut)
        or np.any(validation["t_start"][validation["label"] == INTERICTAL] < cut)
        or np.any(stream["t_start"] < cut)
    ):
        raise LeakageError(f"{fold.name}: windows on the wrong side of the interictal cut")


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
            train_blocks=tuple(f["train_blocks"]),
            val_seizures=tuple(f["val_seizures"]),
            val_interictal_from_s=f["val_interictal_from_s"],
            train_rows=_as_ranges(f["train_rows"]),
            val_rows=_as_ranges(f["val_rows"]),
            val_stream_rows=_as_ranges(f["val_stream_rows"]),
            test_stream_rows=_as_ranges(f["test_stream_rows"]),
        )
        for f in data.pop("folds")
    ]
    return blocks, folds, data


def select_windows(
    table: np.ndarray, allowed: Sequence[int], test: Block | None, buffer_s: float
) -> np.ndarray:
    """Mask of the settled windows of the ``allowed`` blocks outside ``buffer_s`` of the
    ``test`` block, less any that are preictal for the test seizure: the windows a fold
    may train on. With ``test=None`` only the blocks and the settled flag count."""
    return _select(table, allowed, test, buffer_s)


def _select(
    table: np.ndarray, allowed: Sequence[int], test: Block | None, buffer_s: float
) -> np.ndarray:
    """Settled windows of the ``allowed`` blocks outside the buffer around ``test``, less
    any that are preictal for the test seizure."""
    in_blocks = np.isin(table["block_id"], np.asarray(allowed, dtype=np.int32))
    in_blocks &= table["settled"]  # Task 3.4: unsettled windows leave every fold (D38)
    if test is None:
        return in_blocks
    near_test = (table["t_end"] > test.start_s - buffer_s) & (
        table["t_start"] < test.end_s + buffer_s
    )
    test_preictal = (table["label"] == PREICTAL) & (table["seizure_id"] == test.seizure_id)
    return in_blocks & ~near_test & ~test_preictal


def _tail_count(k: int, fraction: float) -> int:
    """How many of ``k`` time-ordered items the validation tail takes: ``ceil(fraction * k)``,
    leaving training at least one, so none when ``k < 2``."""
    if k < 2:
        return 0
    # Round first: 0.3 * 10 is 3.0000000000000004 in floating point, which must give 3.
    return min(math.ceil(round(fraction * k, 9)), k - 1)


def _shares_samples(a: np.ndarray, b: np.ndarray, window_samples: int) -> np.ndarray:
    """Mask over the windows of ``a``: True where one shares a sample with a window of ``b``.

    Both tables name windows of ``window_samples`` samples by ``seg_idx`` and
    ``start_sample``. Windows of different files share no samples.
    """
    if a.size == 0 or b.size == 0:
        return np.zeros(a.size, dtype=bool)
    # One integer key per window; keys of different files lie more than a window apart.
    stride = int(max(a["start_sample"].max(), b["start_sample"].max())) + window_samples + 1
    key_a = a["seg_idx"].astype(np.int64) * stride + a["start_sample"]
    key_b = np.sort(b["seg_idx"].astype(np.int64) * stride + b["start_sample"])
    # The first window of b that starts after key_a - window_samples overlaps a exactly
    # when it starts before key_a + window_samples.
    first = np.searchsorted(key_b, key_a - window_samples, side="right")
    found = first < key_b.size
    starts = key_b[np.minimum(first, key_b.size - 1)]
    return found & (starts < key_a + window_samples)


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
