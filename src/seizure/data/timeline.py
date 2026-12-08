"""Absolute per-case timeline, gaps, seizures and raw int16 caches (SPEC.md, Task 1.4, N2).

Every time in a :class:`Timeline` is in seconds from the start of the case's first
recording. File starts come from the EDF headers. They are cross-checked against the
summary's start times (a difference above 2 s is logged; the header wins), and files
are placed in order of their header start, which makes starts strictly increasing
(see :func:`place_files` for how day rollover and odd file names are handled).

For every file that has all configured channels, the raw samples are cached as
``<interim>/<case>/raw/<file stem>.npy``: int16, channels × samples, in the order of
``data.channels``. N2's rule applies on the way: a channel whose microvolts per count
differ from the case's most common scale by more than 1% is rescaled to that scale,
rounded half up and saturated to int16, and the change is logged in the timeline's
notes.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from seizure.data.chbmit_summary import CaseSummary
from seizure.data.edf_io import EdfError, EdfHeader, MissingChannels, read_channels, read_header

__all__ = [
    "RESCALE_TOLERANCE",
    "START_TOLERANCE_S",
    "Placement",
    "Seizure",
    "Segment",
    "Timeline",
    "TimelineError",
    "build_timeline",
    "case_scale",
    "list_edf_files",
    "natural_key",
    "place_files",
    "rescale_int16",
]

#: Task 1.4: a header/summary start-time difference above this is logged.
START_TOLERANCE_S = 2.0
#: N2: a channel whose scale differs from the case's most common scale by more than this
#: fraction is rescaled to it.
RESCALE_TOLERANCE = 0.01
DAY_S = 86_400
TIMELINE_VERSION = 1


class TimelineError(ValueError):
    """A case whose files cannot be placed on one consistent timeline."""


@dataclass(frozen=True)
class Segment:
    """One EDF file on the case timeline."""

    file: str  # EDF file name, e.g. "chb01_03.edf"
    start_s: float  # seconds from the case origin
    n_samples: int  # samples per channel
    usable: bool  # every configured channel is present; only these have a raw cache
    header_start: str  # ISO start time from the EDF header
    missing_channels: tuple[str, ...] = ()
    uv_per_count: tuple[float, ...] = ()  # header scale of each selected channel
    rescale: tuple[float, ...] | None = None  # N2 factor per channel, if any was rescaled
    source_size: int = 0
    source_mtime_ns: int = 0

    @property
    def stem(self) -> str:
        return self.file[: -len(".edf")] if self.file.lower().endswith(".edf") else self.file


@dataclass(frozen=True)
class Seizure:
    file: str
    onset_s: float  # seconds from the case origin
    offset_s: float


@dataclass(frozen=True)
class Timeline:
    """Segments and seizures of one case in time order (Task 1.4)."""

    case: str
    fs: float
    channels: tuple[str, ...]
    origin: str  # ISO start time of the first recording
    uv_per_count: float | None  # the case's most common scale (N2); None if no file is usable
    segments: tuple[Segment, ...]
    seizures: tuple[Seizure, ...]
    gaps: tuple[tuple[float, float], ...]
    notes: tuple[str, ...] = field(default=())

    def seg_end(self, index: int) -> float:
        seg = self.segments[index]
        return seg.start_s + seg.n_samples / self.fs

    @property
    def end_s(self) -> float:
        return max((self.seg_end(i) for i in range(len(self.segments))), default=0.0)

    @property
    def recorded_s(self) -> float:
        """Recorded time over all files, with or without every configured channel."""
        return sum(seg.n_samples for seg in self.segments) / self.fs

    @property
    def usable_s(self) -> float:
        return sum(seg.n_samples for seg in self.segments if seg.usable) / self.fs

    def cache_path(self, raw_cache_dir: Path, index: int) -> Path:
        return Path(raw_cache_dir) / f"{self.segments[index].stem}.npy"

    # -- JSON ------------------------------------------------------------------------

    def to_dict(self) -> dict:
        data = asdict(self)
        data["version"] = TIMELINE_VERSION
        return data

    @classmethod
    def from_dict(cls, data: Mapping) -> Timeline:
        if data.get("version") != TIMELINE_VERSION:
            raise TimelineError(f"timeline version {data.get('version')} is not {TIMELINE_VERSION}")
        segments = tuple(
            Segment(
                file=s["file"],
                start_s=float(s["start_s"]),
                n_samples=int(s["n_samples"]),
                usable=bool(s["usable"]),
                header_start=s["header_start"],
                missing_channels=tuple(s["missing_channels"]),
                uv_per_count=tuple(float(v) for v in s["uv_per_count"]),
                rescale=None if s["rescale"] is None else tuple(float(v) for v in s["rescale"]),
                source_size=int(s["source_size"]),
                source_mtime_ns=int(s["source_mtime_ns"]),
            )
            for s in data["segments"]
        )
        return cls(
            case=data["case"],
            fs=float(data["fs"]),
            channels=tuple(data["channels"]),
            origin=data["origin"],
            uv_per_count=None if data["uv_per_count"] is None else float(data["uv_per_count"]),
            segments=segments,
            seizures=tuple(
                Seizure(z["file"], float(z["onset_s"]), float(z["offset_s"]))
                for z in data["seizures"]
            ),
            gaps=tuple((float(a), float(b)) for a, b in data["gaps"]),
            notes=tuple(data["notes"]),
        )

    def save(self, path: Path) -> None:
        _atomic_write_text(Path(path), json.dumps(self.to_dict(), indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> Timeline:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class Placement:
    """Where :func:`place_files` put each file."""

    order: tuple[str, ...]  # file names in time order
    starts: tuple[float, ...]  # seconds from the origin, strictly increasing
    origin: datetime
    notes: tuple[str, ...]


def natural_key(name: str) -> tuple:
    """Sort key that orders ``chb02_16``, ``chb02_16+``, ``chb02_17`` and ``chb17a_03``."""
    stem = name[: -len(".edf")] if name.lower().endswith(".edf") else name
    return tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", stem))


def list_edf_files(case_dir: Path) -> list[Path]:
    """The EDF files of a case directory in natural name order.

    Names starting with ``.`` are skipped: macOS writes ``._name`` companion files next
    to every file on exFAT and FAT drives.
    """
    files = [
        p
        for p in Path(case_dir).iterdir()
        if p.is_file() and p.suffix.lower() == ".edf" and not p.name.startswith(".")
    ]
    return sorted(files, key=lambda p: natural_key(p.name))


def place_files(starts: Mapping[str, datetime], durations: Mapping[str, float]) -> Placement:
    """Put files on one timeline by their header start time (date and time of day).

    The de-identified header dates advance consistently within each CHB-MIT case, so
    ordering by the full header start already makes starts strictly increasing across
    midnight (day rollover, Task 1.4). File names are not always in time order
    (chb03_25 was recorded before chb03_24), so names only break exact ties. Two files
    starting at the same second, or a file starting before the previous one ends, are
    errors: the case would hold the same moment twice.
    """
    if not starts:
        raise TimelineError("no files to place")
    order = sorted(starts, key=lambda name: (starts[name], natural_key(name)))
    origin = starts[order[0]]
    seconds = [(starts[name] - origin).total_seconds() for name in order]
    notes = []
    by_name = sorted(starts, key=natural_key)
    if by_name != order:
        moved = [name for name, other in zip(order, by_name, strict=True) if name != other]
        notes.append(
            "file names are not in time order; placed by header start: " + ", ".join(moved)
        )
    for prev, cur, t_prev, t_cur in zip(order, order[1:], seconds, seconds[1:], strict=False):
        if t_cur <= t_prev:
            raise TimelineError(f"{cur} starts at the same time as {prev}")
        prev_end = t_prev + durations[prev]
        if t_cur < prev_end:
            raise TimelineError(
                f"{cur} starts {prev_end - t_cur:.0f} s before {prev} ends; "
                "the files overlap in time"
            )
    return Placement(tuple(order), tuple(seconds), origin, tuple(notes))


def case_scale(scales: Iterable[float]) -> float | None:
    """The most common microvolts per count; ties go to the value seen first (N2)."""
    values = [float(v) for v in scales]
    if not values:
        return None
    counts = Counter(round(v, 12) for v in values)
    best = max(counts.values())
    return next(v for v in values if counts[round(v, 12)] == best)


def rescale_int16(samples: np.ndarray, factors: np.ndarray) -> np.ndarray:
    """N2 rescaling: multiply each channel, round half up and saturate to int16."""
    scaled = np.floor(samples.astype(np.float64) * np.asarray(factors)[:, None] + 0.5)
    return np.clip(scaled, -32768, 32767).astype(np.int16)


def build_timeline(
    case: str,
    edf_paths: Sequence[Path],
    summary: CaseSummary,
    *,
    channels: Sequence[str],
    fs: float,
    raw_cache_dir: Path | None,
    unlisted_seizure_free: Iterable[str] = (),
    previous: Timeline | None = None,
) -> Timeline:
    """Build the timeline of one case and (if ``raw_cache_dir`` is given) its raw caches.

    ``unlisted_seizure_free`` names EDF files that the summary does not list but that are
    known to hold no seizures (chb24's summary lists only its files with seizures). Any
    other file missing from the summary, or listed but absent, is an error. ``previous``
    is the timeline from an earlier run: caches whose source file, channels and scaling
    are unchanged are kept instead of being read again.
    """
    notes: list[str] = list(summary.warnings)
    paths = {Path(p).name: Path(p) for p in edf_paths}
    listed = {entry.name for entry in summary.files}
    absent = sorted(listed - set(paths))
    if absent:
        raise TimelineError(f"{case}: summary lists files that are not on disk: {absent}")
    allowed = set(unlisted_seizure_free)
    unlisted = sorted(set(paths) - listed, key=natural_key)
    unexplained = [name for name in unlisted if name not in allowed]
    if unexplained:
        raise TimelineError(
            f"{case}: files missing from the summary with no proof they are seizure-free: "
            f"{unexplained}"
        )
    if unlisted:
        notes.append(
            f"{len(unlisted)} file(s) not in the summary have no seizure annotations "
            f"and are treated as seizure-free: {', '.join(unlisted)}"
        )

    headers: dict[str, EdfHeader] = {name: read_header(path) for name, path in paths.items()}
    for header in headers.values():
        wrong = sorted({f for f in header.fs if f != fs})
        if wrong:
            raise EdfError(f"{header.path.name}: channels sampled at {wrong} Hz, expected {fs} Hz")
    placement = place_files(
        {name: h.start for name, h in headers.items()},
        {name: h.duration_s for name, h in headers.items()},
    )
    notes.extend(placement.notes)

    no_summary_time = []
    for name in placement.order:
        entry = next((e for e in summary.files if e.name == name), None)
        if entry is None or entry.start_s is None:
            no_summary_time.append(name)
            continue
        tod = _time_of_day_s(headers[name].start)
        diff = (entry.start_s - tod + DAY_S / 2) % DAY_S - DAY_S / 2
        if abs(diff) > START_TOLERANCE_S:
            notes.append(
                f"{name}: summary start {entry.start_hms} differs from the EDF header "
                f"{headers[name].start.time()} by {diff:+.0f} s; the header is used"
            )
    if no_summary_time:
        notes.append(
            f"{len(no_summary_time)} file(s) have no start time in the summary; "
            "EDF header starts used unchecked"
        )

    # Channels and the case scale (N2).
    usable_scales: dict[str, np.ndarray] = {}
    missing: dict[str, tuple[str, ...]] = {}
    for name in placement.order:
        try:
            usable_scales[name] = headers[name].channel_scales(channels)
        except MissingChannels as exc:
            missing[name] = exc.missing
    if missing:
        notes.append(
            f"{len(missing)} file(s) dropped for missing channels: "
            + "; ".join(f"{n} ({', '.join(m)})" for n, m in missing.items())
        )
    scale = case_scale(
        v for name in placement.order if name in usable_scales for v in usable_scales[name]
    )

    previous_segments = {}
    if previous is not None and tuple(previous.channels) == tuple(channels):
        previous_segments = {seg.file: seg for seg in previous.segments}
    segments = []
    for name, start_s in zip(placement.order, placement.starts, strict=True):
        header = headers[name]
        stat = paths[name].stat()
        n_samples = round(header.duration_s * fs)
        rescale = None
        if name in usable_scales:
            assert scale is not None
            factors = usable_scales[name] / scale
            if np.any(np.abs(factors - 1.0) > RESCALE_TOLERANCE):
                factors = np.where(np.abs(factors - 1.0) > RESCALE_TOLERANCE, factors, 1.0)
                rescale = tuple(float(f) for f in factors)
                notes.append(
                    f"{name}: scale {usable_scales[name].tolist()} µV/count differs from the "
                    f"case scale {scale} by more than {RESCALE_TOLERANCE:.0%}; "
                    f"rescaled by {list(rescale)} (N2)"
                )
        segment = Segment(
            file=name,
            start_s=float(start_s),
            n_samples=n_samples,
            usable=name in usable_scales,
            header_start=header.start.isoformat(),
            missing_channels=missing.get(name, ()),
            uv_per_count=tuple(float(v) for v in usable_scales.get(name, ())),
            rescale=rescale,
            source_size=stat.st_size,
            source_mtime_ns=stat.st_mtime_ns,
        )
        if segment.usable and raw_cache_dir is not None:
            _ensure_cache(
                paths[name], segment, channels, fs, raw_cache_dir, previous_segments.get(name)
            )
        segments.append(segment)

    starts_by_name = {seg.file: seg.start_s for seg in segments}
    duration_by_name = {seg.file: seg.n_samples / fs for seg in segments}
    seizures = []
    for entry in summary.files:
        for onset, offset in entry.seizures:
            if offset > duration_by_name[entry.name] + START_TOLERANCE_S:
                raise TimelineError(
                    f"{entry.name}: seizure ends at {offset} s, after the file's "
                    f"{duration_by_name[entry.name]:.0f} s"
                )
            base = starts_by_name[entry.name]
            seizures.append(Seizure(entry.name, base + onset, base + offset))
    seizures.sort(key=lambda z: (z.onset_s, z.offset_s))

    gaps = []
    for a, b in zip(segments, segments[1:], strict=False):
        end = a.start_s + a.n_samples / fs
        if b.start_s > end:
            gaps.append((end, b.start_s))

    return Timeline(
        case=case,
        fs=float(fs),
        channels=tuple(channels),
        origin=placement.origin.isoformat(),
        uv_per_count=scale,
        segments=tuple(segments),
        seizures=tuple(seizures),
        gaps=tuple(gaps),
        notes=tuple(notes),
    )


def _ensure_cache(
    edf_path: Path,
    segment: Segment,
    channels: Sequence[str],
    fs: float,
    raw_cache_dir: Path,
    previous: Segment | None,
) -> None:
    target = Path(raw_cache_dir) / f"{segment.stem}.npy"
    if (
        previous is not None
        and previous.usable
        and previous.source_size == segment.source_size
        and previous.source_mtime_ns == segment.source_mtime_ns
        and previous.rescale == segment.rescale
        and previous.n_samples == segment.n_samples
        and _cache_ok(target, len(channels), segment.n_samples)
    ):
        return
    samples, scales, _ = read_channels(edf_path, channels, fs)
    if samples.shape[1] != segment.n_samples:
        raise TimelineError(
            f"{edf_path.name}: {samples.shape[1]} samples, header says {segment.n_samples}"
        )
    if not np.allclose(scales, segment.uv_per_count, rtol=0, atol=0):
        raise TimelineError(f"{edf_path.name}: scales changed between header and data reads")
    if segment.rescale is not None:
        samples = rescale_int16(samples, np.array(segment.rescale))
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    with tmp.open("wb") as fh:
        np.save(fh, np.ascontiguousarray(samples, dtype=np.int16))
    os.replace(tmp, target)


def _cache_ok(path: Path, n_channels: int, n_samples: int) -> bool:
    try:
        cached = np.load(path, mmap_mode="r")
    except (OSError, ValueError):
        return False
    return cached.dtype == np.int16 and cached.shape == (n_channels, n_samples)


def _time_of_day_s(moment: datetime) -> float:
    return moment.hour * 3600 + moment.minute * 60 + moment.second + moment.microsecond / 1e6


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
