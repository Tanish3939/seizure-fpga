"""Windows as the hardware sees them, for training and scoring (SPEC.md, Task 4.1).

Every window is cut from the filtered int16 cache that ``seizure filter-golden`` wrote
(``<interim>/<case>/filt``, Task 3.4), the golden filter's output (R9). It becomes the
CNN input as N4 makes it on the board: ``x8 = sat(rshift_round(y16, input_shift), 8)``,
with the fold's input shift from ``<results>/filter/results.json`` (Task 3.5, decision
D42). The values stay integers in [-128, 127], stored as float32: the QAT input quantiser
later uses scale 1.

Training augmentation (``augment=True``, decision D46):

- **Amplitude.** Each window's ``y16`` is multiplied by a factor drawn uniformly from
  ``train.augment.amplitude_scale``, rounded half up and saturated to int16, before the
  shift and saturation of N4.
- **Time.** Each window's start moves by a whole number of samples drawn uniformly from
  ``[lo, hi]``, at most ``train.augment.time_shift_samples`` either way. A window may move
  later only when the next row of the training table is a training window of the same
  fold, segment, label and seizure, one hop later (earlier likewise). The moved window
  then lies inside the union of two training windows: inside the label's allowed span,
  inside the recording, settled, and sharing no sample with validation or test (R1).

Unsettled windows and label -1 windows are skipped in every split (Task 4.1, D38).
Scoring a stream, which needs every window including unlabelled ones, goes through
:meth:`CaseData.x8` instead.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from seizure.config import Config
from seizure.data.splits import Block, Fold, load_folds, rows_from_ranges
from seizure.data.timeline import Timeline
from seizure.data.windows import load_windows
from seizure.golden.filter_coeffs import design_sos, quantize_sos
from seizure.golden.filter_fixed import to_x8

__all__ = [
    "SPLITS",
    "CaseData",
    "DatasetError",
    "PooledWindows",
    "RowWindows",
    "WindowDataset",
    "fold_input_shifts",
    "jitter_bounds",
    "scale_y16",
]

SPLITS = ("train", "val", "test")
_INT16 = (-32768, 32767)


class DatasetError(RuntimeError):
    """The cached data of a case are missing or do not match the config."""


def fold_input_shifts(cfg: Config, case: str) -> dict[str, int]:
    """Each fold's input shift, by fold name, from ``<results>/filter/results.json`` (D42)."""
    path = Path(cfg.paths.results) / "filter" / "results.json"
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
        folds = results["cases"][case]["folds"]
    except (OSError, ValueError, KeyError) as exc:
        raise DatasetError(
            f"no input shifts for {case} in {path} ({type(exc).__name__}: {exc}); "
            "run `seizure filter-golden` (make filter-golden) with this config first"
        ) from exc
    shifts = {str(f["fold"]): int(f["input_shift"]) for f in folds}
    bad = {name: s for name, s in shifts.items() if not 0 <= s <= 15}
    if bad:
        raise DatasetError(f"{case}: input shifts outside [0, 15] in {path}: {bad}")
    return shifts


class CaseData:
    """One case's timeline, window tables, folds, input shifts and filtered cache.

    Cache files open lazily as read-only memory maps, so worker processes that train
    folds of the same case share the operating system's page cache.
    """

    def __init__(self, case: str, cfg: Config, shifts: dict[str, int] | None = None) -> None:
        """``shifts`` gives the folds' input shifts instead of Phase 3's results file: an
        external test's patients have no folds (Task 10.4)."""
        interim = Path(cfg.paths.interim) / case
        processed = Path(cfg.paths.processed) / case
        self.case = case
        self.window = cfg.data.window_samples
        self.timeline = Timeline.load(interim / "timeline.json")
        if tuple(self.timeline.channels) != tuple(cfg.data.channels):
            raise DatasetError(
                f"{case}: the cache holds channels {list(self.timeline.channels)}, the config "
                f"asks for {list(cfg.data.channels)}"
            )
        self.train_windows, self.eval_stream = load_windows(processed / "windows.npz")
        blocks, folds, _ = load_folds(processed / "folds.json")
        self.blocks: list[Block] = blocks
        self.folds: list[Fold] = folds
        self.shifts = fold_input_shifts(cfg, case) if shifts is None else dict(shifts)
        missing = [f.name for f in folds if f.name not in self.shifts]
        if missing:
            raise DatasetError(f"{case}: no input shift for fold(s) {missing}")
        self._filt = interim / "filt"
        self._check_manifest(cfg)
        self._segments: dict[int, np.ndarray] = {}

    def fold(self, name: str) -> Fold:
        for fold in self.folds:
            if fold.name == name:
                return fold
        raise KeyError(f"{self.case} has no fold {name!r}")

    def segment(self, seg_idx: int) -> np.ndarray:
        """The filtered ``y16`` of one segment, int16 ``(channels, samples)``, memory-mapped."""
        array = self._segments.get(seg_idx)
        if array is None:
            seg = self.timeline.segments[seg_idx]
            path = self._filt / f"{seg.stem}.npy"
            try:
                array = np.load(path, mmap_mode="r", allow_pickle=False)
            except OSError as exc:
                raise DatasetError(f"{self.case}: no filtered cache {path} ({exc})") from exc
            expected = (len(self.timeline.channels), seg.n_samples)
            if array.dtype != np.int16 or array.shape != expected:
                raise DatasetError(
                    f"{path}: {array.dtype} {array.shape}, expected int16 {expected}"
                )
            self._segments[seg_idx] = array
        return array

    def y16(self, seg_idx: np.ndarray, starts: np.ndarray) -> np.ndarray:
        """Windows ``[n, channels, window]`` of ``y16`` starting at ``starts`` in each segment."""
        n = len(starts)
        out = np.empty((n, len(self.timeline.channels), self.window), dtype=np.int16)
        width = self.window
        for i, (seg, start) in enumerate(zip(seg_idx.tolist(), starts.tolist(), strict=True)):
            segment = self.segment(seg)
            if start < 0 or start + width > segment.shape[1]:
                raise IndexError(f"{self.case}: window at {start} leaves segment {seg}")
            out[i] = segment[:, start : start + width]
        return out

    def x8(
        self, table: np.ndarray, rows: np.ndarray, input_shift: int, chunk: int = 4096
    ) -> Iterator[tuple[np.ndarray, torch.Tensor]]:
        """The rows of a window table as CNN inputs, ``chunk`` at a time: ``(rows, x)`` with
        ``x`` float32 ``[n, channels, window]``. No window is skipped."""
        for a in range(0, rows.size, chunk):
            part = rows[a : a + chunk]
            y16 = self.y16(table["seg_idx"][part], table["start_sample"][part])
            yield part, torch.from_numpy(to_x8(y16, input_shift).astype(np.float32))

    def _check_manifest(self, cfg: Config) -> None:
        path = self._filt / "manifest.json"
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DatasetError(
                f"{self.case}: no filtered cache manifest at {path} ({exc}); run "
                "`seizure filter-golden` (make filter-golden) with this config first"
            ) from exc
        expected = quantize_sos(design_sos(cfg), cfg.filter.coef_frac_bits).tolist()
        if manifest.get("coeffs") != expected:
            raise DatasetError(
                f"{path}: the cache was filtered with other coefficients than the config's "
                "(R9); re-run `seizure filter-golden`"
            )


def scale_y16(y16: np.ndarray, factor: np.ndarray) -> np.ndarray:
    """``y16`` times one factor per window, rounded half up and saturated to int16."""
    scaled = np.floor(y16.astype(np.float64) * factor[:, None, None] + 0.5)
    return np.clip(scaled, *_INT16).astype(np.int16)


def jitter_bounds(
    table: np.ndarray, rows: np.ndarray, max_shift: int, hop: int
) -> tuple[np.ndarray, np.ndarray]:
    """How far each selected window may move: ``lo`` in ``[-max_shift, 0]`` and ``hi`` in
    ``[0, max_shift]``.

    ``rows`` are the selected rows of ``table``, ascending. A window may move later only if
    the next table row is selected too and is the same segment, label and seizure one
    ``hop`` later; earlier likewise with the previous row.
    """
    if max_shift > hop:
        raise ValueError(
            f"a time shift of {max_shift} samples exceeds the {hop}-sample hop between "
            "training windows"
        )
    lo = np.zeros(rows.size, dtype=np.int64)
    hi = np.zeros(rows.size, dtype=np.int64)
    if rows.size < 2 or max_shift == 0:
        return lo, hi
    sel = table[rows]
    joined = (
        (np.diff(rows) == 1)
        & (np.diff(sel["seg_idx"]) == 0)
        & (np.diff(sel["start_sample"]) == hop)
        & (sel["label"][1:] == sel["label"][:-1])
        & (sel["seizure_id"][1:] == sel["seizure_id"][:-1])
    )
    hi[:-1][joined] = max_shift
    lo[1:][joined] = -max_shift
    return lo, hi


class RowWindows(Dataset):
    """The labelled, settled windows among ``rows`` of one of a case's window tables, as
    CNN inputs with the given input shift.

    ``table`` is ``data.train_windows`` or ``data.eval_stream``; augmentation (D46) needs
    the training table, whose hop the time jitter respects. Rows are kept in ascending
    order. Phase 6 builds its datasets this way; :class:`WindowDataset` picks the rows
    and the shift of a fold's split.
    """

    def __init__(
        self,
        data: CaseData,
        table: np.ndarray,
        rows: np.ndarray,
        input_shift: int,
        cfg: Config,
        augment: bool = False,
        *,
        rng: np.random.Generator | None = None,
    ) -> None:
        if augment and table is not data.train_windows:
            raise ValueError("augmentation is for windows of the training table only")
        if not 0 <= int(input_shift) <= 15:
            raise ValueError(f"input_shift must lie in [0, 15], got {input_shift}")
        self.data = data
        self.table = table
        self.input_shift = int(input_shift)
        rows = np.unique(np.asarray(rows, dtype=np.int64))
        keep = (self.table["label"][rows] >= 0) & self.table["settled"][rows]
        self.rows = rows[keep]
        self.labels = self.table["label"][self.rows].astype(np.int64)
        self.augment = augment
        self.rng = rng if rng is not None else np.random.default_rng(cfg.seed)
        self.amplitude = tuple(cfg.train.augment.amplitude_scale)
        if augment:
            self.lo, self.hi = jitter_bounds(
                self.table,
                self.rows,
                cfg.train.augment.time_shift_samples,
                cfg.data.train_hop_samples,
            )

    def __len__(self) -> int:
        return int(self.rows.size)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        x, y = self.batch(np.asarray([index], dtype=np.int64))
        return x[0], int(y[0])

    def batch(self, index: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Windows ``index`` of this dataset at once: x8 as float32 ``[n, ch, window]``
        and the labels as int64 ``[n]``. Augmentation draws from ``self.rng``."""
        index = np.asarray(index, dtype=np.int64)
        rows = self.rows[index]
        starts = self.table["start_sample"][rows].astype(np.int64)
        if self.augment:
            starts = starts + self.rng.integers(self.lo[index], self.hi[index], endpoint=True)
        y16 = self.data.y16(self.table["seg_idx"][rows], starts)
        if self.augment:
            factor = self.rng.uniform(self.amplitude[0], self.amplitude[1], size=index.size)
            y16 = scale_y16(y16, factor)
        x8 = to_x8(y16, self.input_shift)
        return torch.from_numpy(x8.astype(np.float32)), torch.from_numpy(self.labels[index])


class WindowDataset(RowWindows):
    """The labelled, settled windows of one split of one fold.

    ``split`` is ``"train"`` or ``"val"`` (rows of the training table, Task 1.7) or
    ``"test"`` (the test block's labelled windows of the evaluation stream). ``fold`` is
    a :class:`~seizure.data.splits.Fold` or a fold name. Pass ``data`` to share one
    :class:`CaseData` between datasets, and ``rng`` to seed the augmentation.
    """

    def __init__(
        self,
        case: str,
        fold: Fold | str,
        split: str,
        cfg: Config,
        augment: bool = False,
        *,
        data: CaseData | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        if augment and split != "train":
            raise ValueError("augmentation is for the training split only")
        data = data if data is not None else CaseData(case, cfg)
        if data.case != case:
            raise ValueError(f"data are for {data.case}, not {case}")
        self.fold = fold if isinstance(fold, Fold) else data.fold(fold)
        self.split = split
        if split == "test":
            table, ranges = data.eval_stream, self.fold.test_stream_rows
        else:
            table = data.train_windows
            ranges = self.fold.train_rows if split == "train" else self.fold.val_rows
        super().__init__(
            data,
            table,
            rows_from_ranges(ranges),
            data.shifts[self.fold.name],
            cfg,
            augment,
            rng=rng,
        )


class PooledWindows:
    """Several :class:`RowWindows` read as one dataset, in order: what
    :func:`seizure.train.train_fp32.fit` and ``predict`` need (``labels``, ``len`` and
    ``batch``). Phase 6 pools the windows of several cases this way for a cross-patient
    model; each part keeps its own input shift and augmentation generator."""

    def __init__(self, parts: list[RowWindows]) -> None:
        if not parts:
            raise ValueError("a pooled dataset needs at least one part")
        self.parts = list(parts)
        sizes = np.asarray([len(p) for p in self.parts], dtype=np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(sizes)])
        self.labels = np.concatenate([p.labels for p in self.parts])

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def batch(self, index: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Windows ``index`` of the pooled dataset, in the order given."""
        index = np.asarray(index, dtype=np.int64)
        if index.size and (index.min() < 0 or index.max() >= len(self)):
            raise IndexError(f"index outside the {len(self)} pooled windows")
        part_of = np.searchsorted(self.offsets, index, side="right") - 1
        first = self.parts[0]
        n_ch, width = len(first.data.timeline.channels), first.data.window
        x = torch.empty((index.size, n_ch, width), dtype=torch.float32)
        y = torch.empty(index.size, dtype=torch.int64)
        for p in np.unique(part_of).tolist():
            where = np.flatnonzero(part_of == p)
            xp, yp = self.parts[p].batch(index[where] - self.offsets[p])
            at = torch.from_numpy(where)
            x[at] = xp
            y[at] = yp
        return x, y
