"""Window index tables (SPEC.md, Task 1.6), saved as ``<processed>/<case>/windows.npz``.

Windows start at whole multiples of the hop from the start of each usable segment
(a file with every configured channel) and never cross a segment boundary.

``train_windows``
    Every labelled window (label 0 or 1) at ``data.train_hop_s``. Overlap is allowed
    here because these rows only ever feed training and validation (R1).
``eval_stream``
    Every window at ``data.eval_hop_s``, labelled or not (label 0, 1 or -1), in time
    order. ``segment_break`` is set on the first window of each segment. Alarms are
    evaluated on this stream.

Both tables are NumPy structured arrays in time order with the fields ``seg_idx``,
``start_sample``, ``t_start``, ``t_end``, ``label``, ``seizure_id``, ``block_id`` and
``settled`` (``eval_stream`` adds ``segment_break``). ``seg_idx`` indexes
``Timeline.segments``, ``seizure_id`` indexes ``Timeline.seizures`` (-1 unless preictal)
and ``block_id`` indexes the blocks of :mod:`seizure.data.splits` (-1 outside every
block).

``settled`` (Task 3.4) is false for a window that starts less than ``filter.settle_s``
after its segment's start, while the filter, reset at every segment start, settles.
Folds leave unsettled windows out, as if each recording started ``settle_s`` later
(decision D38).
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from seizure.config import Config
from seizure.data.labels import LabelParams, SeizureLabels, label_windows
from seizure.data.splits import Block, assign_blocks
from seizure.data.timeline import Timeline

__all__ = [
    "EVAL_DTYPE",
    "TRAIN_DTYPE",
    "WindowParams",
    "build_windows",
    "load_windows",
    "save_windows",
    "window_starts",
]

_FIELDS = [
    ("seg_idx", "<i4"),
    ("start_sample", "<i8"),
    ("t_start", "<f8"),
    ("t_end", "<f8"),
    ("label", "i1"),
    ("seizure_id", "<i4"),
    ("block_id", "<i4"),
    ("settled", "?"),
]
TRAIN_DTYPE = np.dtype(_FIELDS)
EVAL_DTYPE = np.dtype([*_FIELDS, ("segment_break", "?")])


@dataclass(frozen=True)
class WindowParams:
    fs: float
    window_samples: int
    train_hop_samples: int
    eval_hop_samples: int
    settle_samples: int = 0  # windows starting earlier in their segment are unsettled

    @classmethod
    def from_config(cls, cfg: Config) -> WindowParams:
        return cls(
            fs=float(cfg.data.fs),
            window_samples=cfg.data.window_samples,
            train_hop_samples=cfg.data.train_hop_samples,
            eval_hop_samples=cfg.data.eval_hop_samples,
            # Round first, so that 30 s × 256 Hz is exactly 7680 samples.
            settle_samples=math.ceil(round(cfg.filter.settle_s * cfg.data.fs, 9)),
        )


def window_starts(n_samples: int, window: int, hop: int) -> np.ndarray:
    """First sample of every whole window in a segment of ``n_samples``."""
    if window <= 0 or hop <= 0:
        raise ValueError("window and hop must be positive")
    if n_samples < window:
        return np.zeros(0, dtype=np.int64)
    return np.arange(0, n_samples - window + 1, hop, dtype=np.int64)


def build_windows(
    timeline: Timeline,
    flags: SeizureLabels,
    label_params: LabelParams,
    params: WindowParams,
    blocks: Sequence[Block],
) -> tuple[np.ndarray, np.ndarray]:
    """``(train_windows, eval_stream)`` for one case."""
    if params.fs != timeline.fs:
        raise ValueError(f"window fs {params.fs} differs from timeline fs {timeline.fs}")
    train_parts, eval_parts = [], []
    for seg_idx, segment in enumerate(timeline.segments):
        if not segment.usable:
            continue
        for hop, parts, keep_unlabelled in (
            (params.train_hop_samples, train_parts, False),
            (params.eval_hop_samples, eval_parts, True),
        ):
            starts = window_starts(segment.n_samples, params.window_samples, hop)
            t_start = segment.start_s + starts / params.fs
            t_end = t_start + params.window_samples / params.fs
            label, seizure_id = label_windows(
                t_start, t_end, timeline.seizures, flags, label_params
            )
            block_id = assign_blocks(t_start, t_end, blocks)
            keep = np.ones(starts.size, dtype=bool) if keep_unlabelled else label >= 0
            table = np.zeros(
                int(np.count_nonzero(keep)), dtype=EVAL_DTYPE if keep_unlabelled else TRAIN_DTYPE
            )
            table["seg_idx"] = seg_idx
            table["start_sample"] = starts[keep]
            table["t_start"] = t_start[keep]
            table["t_end"] = t_end[keep]
            table["label"] = label[keep]
            table["seizure_id"] = seizure_id[keep]
            table["block_id"] = block_id[keep]
            table["settled"] = starts[keep] >= params.settle_samples
            if keep_unlabelled:
                table["segment_break"] = starts[keep] == 0
            parts.append(table)
    train = np.concatenate(train_parts) if train_parts else np.zeros(0, TRAIN_DTYPE)
    stream = np.concatenate(eval_parts) if eval_parts else np.zeros(0, EVAL_DTYPE)
    for table in (train, stream):
        if table.size and np.any(np.diff(table["t_start"]) < 0):
            raise ValueError(f"{timeline.case}: windows are not in time order")
    return train, stream


def save_windows(path: Path, train_windows: np.ndarray, eval_stream: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        np.savez(fh, train_windows=train_windows, eval_stream=eval_stream)
    os.replace(tmp, path)


def load_windows(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Both tables of one case, checked against the current fields."""
    with np.load(Path(path), allow_pickle=False) as data:
        train, stream = data["train_windows"], data["eval_stream"]
    for name, table, dtype in (
        ("train_windows", train, TRAIN_DTYPE),
        ("eval_stream", stream, EVAL_DTYPE),
    ):
        if table.dtype != dtype:
            raise ValueError(
                f"{path}: {name} has fields {table.dtype.names}, expected {dtype.names}; "
                "rebuild the window tables with `make data`"
            )
    return train, stream
