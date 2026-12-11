"""Test streams for the board (SPEC.md, Task 9.4): ``seizure export-stream``.

The board replays one fold's test block, window by window, through the accelerator and
through the golden model on its ARM (``board/verify/replay_stream.py``). Its scores must
equal the host's golden scores for that fold (Phase 5), so the stream must reproduce
what the host scored:

- **Raw samples from each segment's start.** The host's filtered cache was made by
  resetting the filter where each recording segment starts and running it over the
  whole segment (Task 3.4). A test block starts somewhere inside a segment, after
  windows that are not scored (the unsettled start, earlier blocks). So for every
  segment the block touches, the stream holds every window from the segment's first to
  the last test window in it. ``RESET_FILTER`` is set on each segment's first window,
  and the filter state then matches the cache's at every window. Evaluation windows
  tile each segment from its start (``data.eval_hop_s`` equals ``data.window_s``), so
  the stream's windows are contiguous within a segment; anything else is refused.
- **What scores and alarms read.** ``scored`` marks the fold's test windows, in the
  order the host evaluates them; ``breaks`` marks where smoothing restarts among them
  (:func:`seizure.eval.alarms.stream_breaks`, as Phase 5's evaluation); ``t_end`` holds
  their end times; ``alarms`` holds the fold's threshold, the smoothing length and the
  refractory period.

For case ``chbNN`` and fold ``i`` (Phase 5's ``fold_i``, the test block's index), three
files go to ``--out`` (default ``<processed>/streams``, never into git: the samples are
raw data, R14): ``chbNN_fold<i>.npy`` (int16 ``(windows, channels, 512)``),
``chbNN_fold<i>.json`` and ``chbNN_fold<i>.bin``, a copy of the fold's profile. By default
each included case exports its first fold with Phase 5 results (the acceptance needs at
least one full test stream per included patient).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from seizure.config import Config
from seizure.data.build import provenance
from seizure.data.splits import Fold, load_folds, rows_from_ranges
from seizure.data.timeline import Timeline
from seizure.data.windows import load_windows
from seizure.eval.alarms import stream_breaks
from seizure.golden.blob import BlobError, ProfileError, unpack

__all__ = [
    "FORMAT",
    "STREAMS_DIR",
    "ExportError",
    "StreamPlan",
    "export_stream",
    "fold_results",
    "plan_stream",
    "run_export",
    "streams_dir",
]

FORMAT = 1
STREAMS_DIR = "streams"


class ExportError(RuntimeError):
    """A stream cannot be exported as the board needs it."""


@dataclass(frozen=True)
class StreamPlan:
    """Which evaluation-stream rows a stream holds, and what each one is for."""

    rows: np.ndarray  # eval_stream rows, in time order
    reset: np.ndarray  # bool per row: the first window of a segment
    scored: np.ndarray  # bool per row: a test window of the fold
    breaks: np.ndarray  # positions among the scored rows where smoothing restarts
    t_end: np.ndarray  # end time of each scored row


def streams_dir(cfg: Config) -> Path:
    return Path(cfg.paths.processed) / STREAMS_DIR


def fold_results(cfg: Config, case: str, index: int) -> tuple[Path, Path, Path]:
    """Phase 5's ``metrics.json``, ``scores.npz`` and profile of fold ``index``."""
    from seizure.train.train_qat import profile_path, run_dir

    out = run_dir(cfg) / case / f"fold_{index}"
    return out / "metrics.json", out / "scores.npz", profile_path(cfg, case, index)


def plan_stream(eval_stream: np.ndarray, fold: Fold, window: int) -> StreamPlan:
    """The rows of every segment the fold's test block touches, from the segment's
    start to its last test window."""
    test_rows = rows_from_ranges(fold.test_stream_rows)
    if test_rows.size == 0:
        raise ExportError(f"{fold.name} has no test windows")
    seg, start = eval_stream["seg_idx"], eval_stream["start_sample"]
    parts = []
    for s in np.unique(seg[test_rows]):
        last = int(start[test_rows][seg[test_rows] == s].max())
        rows = np.flatnonzero((seg == s) & (start <= last))
        if not np.array_equal(start[rows], np.arange(rows.size, dtype=np.int64) * window):
            raise ExportError(
                f"{fold.name}: the windows of segment {int(s)} do not tile it from its start, "
                "so the board's filter could not follow the host's cache"
            )
        parts.append(rows)
    rows = np.concatenate(parts)
    if np.any(np.diff(rows) <= 0):
        raise ExportError(f"{fold.name}: the segments' rows are not in time order")
    scored = np.isin(rows, test_rows)
    if not np.array_equal(rows[scored], test_rows):
        raise ExportError(f"{fold.name}: the stream does not hold every test window in order")
    breaks = np.flatnonzero(stream_breaks(test_rows, eval_stream["segment_break"]))
    return StreamPlan(rows, start[rows] == 0, scored, breaks, eval_stream["t_end"][test_rows])


def _runs(mask: np.ndarray) -> list[list[int]]:
    """``[start, stop)`` runs of True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return [[int(a), int(b)] for a, b in zip(edges[::2], edges[1::2], strict=True)]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def export_stream(cfg: Config, case: str, index: int, out_dir: Path) -> dict[str, Any]:
    """Write one fold's stream; returns its metadata."""
    window = cfg.data.window_samples
    if round(cfg.data.eval_hop_s * cfg.data.fs) != window:
        raise ExportError(
            "data.eval_hop_s must equal data.window_s: the board filters windows back to back"
        )
    metrics_path, scores_path, profile_src = fold_results(cfg, case, index)
    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        blob = profile_src.read_bytes()
    except (OSError, ValueError) as exc:
        raise ExportError(
            f"{case} fold {index}: no Phase 5 results ({exc}); run make quant"
        ) from exc
    evaluation = metrics["evaluations"][0]
    record = metrics.get("profile") or {}
    if hashlib.sha256(blob).hexdigest() != record.get("sha256"):
        raise ExportError(f"{profile_src}: SHA-256 differs from {metrics_path}")
    try:
        profile = unpack(blob)
    except (BlobError, ProfileError) as exc:
        raise ExportError(f"{profile_src}: {exc}") from exc
    interim = Path(cfg.paths.interim) / case
    processed = Path(cfg.paths.processed) / case
    timeline = Timeline.load(interim / "timeline.json")
    _, eval_stream = load_windows(processed / "windows.npz")
    _, folds, _ = load_folds(processed / "folds.json")
    fold = next((f for f in folds if f.name == evaluation["fold"]), None)
    if fold is None:
        raise ExportError(f"{case}: no fold {evaluation['fold']} in {processed / 'folds.json'}")
    if profile.n_channels != len(timeline.channels):
        raise ExportError(
            f"{profile_src} has {profile.n_channels} channels, the cache {len(timeline.channels)}"
        )
    plan = plan_stream(eval_stream, fold, window)
    stem = f"{case}_fold{index}"
    out_dir.mkdir(parents=True, exist_ok=True)
    npy = out_dir / f"{stem}.npy"
    shape = (int(plan.rows.size), len(timeline.channels), window)
    samples = np.lib.format.open_memmap(npy, mode="w+", dtype=np.int16, shape=shape)
    seg = eval_stream["seg_idx"][plan.rows]
    pos = 0
    raw_dir = interim / "raw"
    for s in np.unique(seg):
        segment = timeline.segments[int(s)]
        raw = np.load(timeline.cache_path(raw_dir, int(s)), mmap_mode="r", allow_pickle=False)
        if raw.dtype != np.int16 or raw.shape != (len(timeline.channels), segment.n_samples):
            raise ExportError(f"{case}/{segment.file}: raw cache {raw.dtype} {raw.shape}")
        count = int(np.count_nonzero(seg == s))
        block = np.asarray(raw[:, : count * window]).reshape(shape[1], count, window)
        samples[pos : pos + count] = block.transpose(1, 0, 2)
        pos += count
    samples.flush()
    del samples
    shutil.copyfile(profile_src, out_dir / f"{stem}.bin")
    meta = {
        "format": FORMAT,
        "case": case,
        "fold": fold.name,
        "fold_index": index,
        "n_channels": shape[1],
        "window_samples": window,
        "fs": cfg.data.fs,
        "windows": shape[0],
        "samples": {"file": npy.name, "sha256": _sha256(npy), "dtype": "int16", "shape": shape},
        "profile": {
            "file": f"{stem}.bin",
            "sha256": record["sha256"],
            "profile_id": profile.profile_id,
            "source": str(profile_src),
        },
        "reset": [int(i) for i in np.flatnonzero(plan.reset)],
        "scored": _runs(plan.scored),
        "breaks": [int(i) for i in plan.breaks],
        "t_end": [float(t) for t in plan.t_end],
        "rows": _runs(np.isin(np.arange(eval_stream.size), plan.rows)),
        "alarms": {
            "threshold": float(evaluation["threshold"]),
            "smooth_windows": cfg.alarms.smooth_windows,
            "refractory_s": cfg.refractory_s,
        },
        "host": {"metrics": str(metrics_path), "scores": str(scores_path)},
        **provenance(cfg),
    }
    (out_dir / f"{stem}.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return meta


def _default_fold(cfg: Config, case: str) -> int:
    """The first fold with Phase 5 results."""
    from seizure.train.train_qat import run_dir

    found = sorted(
        int(p.name.removeprefix("fold_"))
        for p in (run_dir(cfg) / case).glob("fold_*")
        if (p / "metrics.json").is_file()
    )
    if not found:
        raise ExportError(f"{case}: no Phase 5 fold results under {run_dir(cfg) / case}")
    return found[0]


def run_export(
    cfg: Config, cases: Sequence[str] | None, fold: int | None, out_dir: Path | None
) -> list[dict[str, Any]]:
    """Export one stream per case (every included case by default)."""
    if cases is None:
        listed = json.loads((Path(cfg.paths.processed) / "cases.json").read_text("utf-8"))
        cases = list(listed["included"])
    target = streams_dir(cfg) if out_dir is None else out_dir
    return [
        export_stream(cfg, case, _default_fold(cfg, case) if fold is None else fold, target)
        for case in cases
    ]
