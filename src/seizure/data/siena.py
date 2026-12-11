"""The Siena Scalp EEG Database as Phase 1 cases (SPEC.md, Task 10.4; N2).

Siena (PhysioNet, version 1.0.0, CC BY 4.0; Detti et al. 2020) holds 14 patients'
referential 10-20 scalp EEG at 512 Hz, one EDF file per recording, with the seizure times
of each patient in a text file, ``PNxx/Seizures-list-PNxx.txt``. Every recording holds at
least one seizure. This module makes each patient a case with the same files as a
CHB-MIT case after ``seizure build-data``, so that Phases 1 to 6 run on it unchanged:
``<interim>/<patient>/{timeline.json, raw/<file>.npy}`` and
``<processed>/<patient>/{windows.npz, folds.json}``. Siena has no patient-specific folds:
the external test trains nothing per patient beyond Phase 6's stages.

**Annotations** (:func:`parse_seizure_list`). The text files were typed by hand, and the
parser takes them as they are (never edited, SPEC.md Part D). A seizure starts at a line
``Seizure n <k>``; ``File name``, ``Registration start/end time`` and ``(Seizure)
start/end time`` lines follow, in any order, and a seizure inherits the file and
registration times given before it (PN01's file lists them once for two seizures). Times
are ``hh.mm.ss``, with ``:`` or ``.`` between the parts. A field holding two times (a
clinical and an electrical onset, or an end given as ``a opure b``, "a or b") is kept
whole: the seizure starts at the earliest and ends at the latest, so that its span
covers every reading. Other lines (the channel list, notes) are ignored.

**Files.** An entry's file is found by its name (any case), then with the letter O read
as a zero in the patient code (``PNO6-1.edf``), then as the patient's one EDF file whose
header starts at the entry's registration time (``PN01.edf`` names ``PN01-1.edf``). The
EDF header's start time wins over the annotation's registration time, as for CHB-MIT;
a difference over 2 s is noted.

**The timeline** (:func:`place_by_number`). The EDF headers' dates are de-identified (1
January), so only times of day are known. Files are taken in the order of their numbers
(the annotations number the seizures, and the files are named after them), and each one
starts at the first moment after the previous file's end that matches its header's time
of day. The gaps between files are therefore lower bounds: the 4 h interictal margin and
the 30 min leading gap can only exclude more data with them, never less (decision D93).

**Samples** (N2). For every bipolar pair of ``data.channels`` (``F7-T7`` is F7 minus T7;
the old 10-20 names T3, T4, T5 and T6 are T7, T8, P7 and P8), the two electrodes' EDF
digital values are taken to microvolts with their header scales and subtracted, the
difference is resampled 512 → 256 Hz with ``scipy.signal.resample_poly(x, 1, 2)`` on
floats, divided by CHB-MIT's microvolts per count, rounded half up and saturated to
int16. The scale factor and any saturation are logged. A patient missing an electrode
is dropped, as is one whose annotations cannot be mapped onto its files.
"""

from __future__ import annotations

import logging
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyedflib
from scipy.signal import resample_poly

from seizure.config import Config
from seizure.data.build import provenance
from seizure.data.edf_io import EdfError, EdfHeader, MissingChannels, read_header
from seizure.data.labels import (
    INTERICTAL,
    PREICTAL,
    LabelParams,
    decide_inclusion,
    seizure_labels,
)
from seizure.data.splits import make_blocks, save_folds
from seizure.data.timeline import (
    START_TOLERANCE_S,
    Segment,
    Seizure,
    Timeline,
    TimelineError,
    natural_key,
)
from seizure.data.windows import WindowParams, build_windows, save_windows

__all__ = [
    "ELECTRODE_ALIASES",
    "SIENA_FS",
    "SIENA_MIN_LEADING",
    "SeizureEntry",
    "SeizureList",
    "SienaCase",
    "SienaError",
    "build_siena_case",
    "electrode_key",
    "find_electrodes",
    "list_patients",
    "map_seizures",
    "montage_pairs",
    "parse_seizure_list",
    "parse_seizure_list_text",
    "place_by_number",
    "read_bipolar",
]

log = logging.getLogger(__name__)

#: Siena's sampling rate (Task 10.4: "expected 512 Hz"); resampled to ``data.fs``.
SIENA_FS = 512.0
#: Siena's inclusion: at least one scorable leading seizure; every other Phase 1 rule is
#: unchanged (decision D91, the user's, made before the data was seen).
SIENA_MIN_LEADING = 1
#: Mains frequency where Siena was recorded (Italy), so its notch: Task 3.1's 50 Hz set,
#: which profiles carry like any other coefficients (decisions D93). A property of the
#: dataset, like its sampling rate, not a tuned setting (R7).
SIENA_MAINS_HZ = 50.0
#: The old 10-20 names Siena's labels use, by their new names in ``data.channels``.
ELECTRODE_ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
DAY_S = 86_400
SEIZURE_LIST = "Seizures-list-{patient}.txt"

_PATIENT = re.compile(r"PN\d{2}")
_TIME = re.compile(r"(?<!\d)(\d{1,2})\s*[.:]\s*(\d{2})\s*[.:]\s*(\d{2})(?!\d)")
_SEIZURE = re.compile(r"seizure\s+n\s*(\d+)", re.IGNORECASE)
_FILE = re.compile(r"file\s+name\s*:\s*(\S+)", re.IGNORECASE)
_REGISTRATION = re.compile(r"registration\s+(start|end)\s+time\s*:(.*)", re.IGNORECASE)
_EVENT = re.compile(r"(?:seizure\s+)?(start|end)\s+time\s*:(.*)", re.IGNORECASE)
_FS = re.compile(r"data\s+sampling\s+rate\s*:\s*([0-9.]+)\s*hz", re.IGNORECASE)
_LETTER_O = re.compile(r"^PNO(\d)")
_INT16 = (-32768, 32767)


class SienaError(ValueError):
    """A patient whose annotations, files or channels cannot be used: it is dropped."""


@dataclass(frozen=True)
class SeizureEntry:
    """One ``Seizure n`` entry of a seizure list, as written; times in seconds of the day."""

    number: int
    line: int
    file: str
    registration_start: int | None
    registration_end: int | None
    onsets: tuple[int, ...]  # every time in the start field
    offsets: tuple[int, ...]  # every time in the end field


@dataclass(frozen=True)
class SeizureList:
    patient: str
    fs: float | None  # "Data Sampling Rate", if given
    entries: tuple[SeizureEntry, ...]


@dataclass
class _Open:
    number: int
    line: int
    file: str | None
    registration: list[int | None]
    onsets: tuple[int, ...] = ()
    offsets: tuple[int, ...] = ()


def _times(text: str, lineno: int) -> tuple[int, ...]:
    found = []
    for h, m, s in _TIME.findall(text):
        hour, minute, second = int(h), int(m), int(s)
        if hour > 23 or minute > 59 or second > 59:
            raise SienaError(f"line {lineno}: {h}.{m}.{s} is not a time of day")
        found.append(hour * 3600 + minute * 60 + second)
    if not found:
        raise SienaError(f"line {lineno}: no time in {text.strip()!r}")
    return tuple(found)


def hms(seconds: float) -> str:
    """Seconds of the day as ``hh.mm.ss``, the annotations' own format."""
    s = int(round(seconds)) % DAY_S
    return f"{s // 3600:02d}.{s % 3600 // 60:02d}.{s % 60:02d}"


def parse_seizure_list_text(text: str, patient: str) -> SeizureList:
    """Parse one ``Seizures-list-PNxx.txt`` (see the module docstring for the rules)."""
    entries: list[_Open] = []
    current_file: str | None = None
    registration: list[int | None] = [None, None]
    fs = None
    opened: _Open | None = None
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if (m := _FS.match(line)) is not None:
            fs = float(m.group(1))
        elif (m := _SEIZURE.match(line)) is not None:
            opened = _Open(int(m.group(1)), lineno, current_file, list(registration))
            entries.append(opened)
        elif (m := _FILE.match(line)) is not None:
            name = m.group(1)
            if name != current_file:
                registration = [None, None]
            current_file = name
            if opened is not None:
                if opened.onsets or opened.offsets:
                    raise SienaError(
                        f"line {lineno}: a file name after seizure {opened.number}'s times"
                    )
                opened.file = name
                opened.registration = list(registration)
        elif (m := _REGISTRATION.match(line)) is not None:
            which = 0 if m.group(1).lower() == "start" else 1
            registration[which] = _times(m.group(2), lineno)[0]
            if opened is not None and opened.file == current_file:
                opened.registration[which] = registration[which]
        elif (m := _EVENT.match(line)) is not None:
            if opened is None:
                raise SienaError(f"line {lineno}: a seizure time before any 'Seizure n' line")
            times = _times(m.group(2), lineno)
            if m.group(1).lower() == "start":
                if opened.onsets:
                    raise SienaError(f"line {lineno}: seizure {opened.number} starts twice")
                opened.onsets = times
            else:
                if opened.offsets:
                    raise SienaError(f"line {lineno}: seizure {opened.number} ends twice")
                opened.offsets = times
    if not entries:
        raise SienaError(f"{patient}: the seizure list holds no 'Seizure n' entry")
    done = []
    for e in entries:
        missing = [
            what
            for what, value in (
                ("file name", e.file),
                ("start time", e.onsets),
                ("end time", e.offsets),
            )
            if not value
        ]
        if missing:
            raise SienaError(f"seizure {e.number} (line {e.line}) has no {' or '.join(missing)}")
        assert e.file is not None
        done.append(
            SeizureEntry(
                e.number, e.line, e.file, e.registration[0], e.registration[1], e.onsets, e.offsets
            )
        )
    return SeizureList(patient, fs, tuple(done))


def parse_seizure_list(path: str | Path) -> SeizureList:
    path = Path(path)
    found = _PATIENT.search(path.name)
    patient = found.group(0) if found else path.stem
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise SienaError(f"{patient}: cannot read {path} ({exc})") from exc
    return parse_seizure_list_text(text, patient)


# ------------------------------------------------------------------ files and channels


def list_patients(raw_dir: Path) -> list[str]:
    """Patient folders (``PNxx``) of a Siena mirror, in order."""
    return sorted(
        p.name for p in Path(raw_dir).iterdir() if p.is_dir() and _PATIENT.fullmatch(p.name)
    )


def _edf_files(patient_dir: Path) -> list[Path]:
    files = [
        p
        for p in patient_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".edf" and not p.name.startswith(".")
    ]
    return sorted(files, key=lambda p: natural_key(p.name))


def electrode_key(label: str) -> str:
    """An EDF label or montage electrode as one name: ``EEG Fp1`` → ``FP1``, ``T3`` → ``T7``."""
    name = label.strip().upper()
    if name.startswith("EEG "):
        name = name[4:].strip()
    return ELECTRODE_ALIASES.get(name, name)


def montage_pairs(channels: Sequence[str]) -> list[tuple[str, str]]:
    """``data.channels`` as electrode pairs: ``F7-T7`` → (``F7``, ``T7``)."""
    pairs = []
    for name in channels:
        parts = name.split("-")
        if len(parts) != 2 or not all(p.strip() for p in parts):
            raise SienaError(f"channel {name!r} is not a bipolar pair 'A-B'")
        pairs.append((electrode_key(parts[0]), electrode_key(parts[1])))
    return pairs


def find_electrodes(
    labels: Sequence[str], needed: Sequence[str], path: str | Path = ""
) -> dict[str, int]:
    """The index of each needed electrode among ``labels`` (the first label wins);
    :class:`MissingChannels` names every electrode that is not there."""
    first: dict[str, int] = {}
    for index, label in enumerate(labels):
        first.setdefault(electrode_key(label), index)
    missing = [e for e in needed if e not in first]
    if missing:
        raise MissingChannels(path, missing)
    return {e: first[e] for e in needed}


def _tod(moment: datetime) -> int:
    return moment.hour * 3600 + moment.minute * 60 + moment.second


def _tod_diff(a: float, b: float) -> float:
    """``a - b`` on the clock, in (-12 h, 12 h]."""
    return (a - b + DAY_S / 2) % DAY_S - DAY_S / 2


def place_by_number(headers: Mapping[str, EdfHeader]) -> tuple[list[str], list[float]]:
    """File names in number order and their starts, in seconds from the first file's.

    Each file starts at the first moment at or after the previous file's end whose time
    of day is its header's (the dates are de-identified): the gaps are lower bounds.
    """
    order = sorted(headers, key=natural_key)
    starts: list[float] = []
    origin_tod = _tod(headers[order[0]].start)
    for i, name in enumerate(order):
        header = headers[name]
        if header.duration_s >= DAY_S:
            raise SienaError(
                f"{name} lasts {header.duration_s / 3600:.1f} h: times of day are ambiguous"
            )
        if i == 0:
            starts.append(0.0)
            continue
        prev_end = starts[-1] + headers[order[i - 1]].duration_s
        clock = (origin_tod + prev_end) % DAY_S
        starts.append(prev_end + (_tod(header.start) - clock) % DAY_S)
    return order, starts


def _match_file(entry: SeizureEntry, headers: Mapping[str, EdfHeader]) -> tuple[str, str | None]:
    """The EDF file an entry names, and a note when it is not found by its exact name."""
    by_upper = {name.upper(): name for name in headers}
    key = entry.file.upper()
    if key in by_upper:
        return by_upper[key], None
    fixed = _LETTER_O.sub(r"PN0\1", key)
    if fixed in by_upper:
        name = by_upper[fixed]
        return (
            name,
            f"seizure {entry.number}: {entry.file} read as {name} (the letter O for a zero)",
        )
    if entry.registration_start is not None:
        hits = [
            name
            for name, h in headers.items()
            if abs(_tod_diff(_tod(h.start), entry.registration_start)) <= START_TOLERANCE_S
        ]
        if len(hits) == 1:
            return hits[0], (
                f"seizure {entry.number}: {entry.file} names no file; {hits[0]} starts at its "
                f"registration time {hms(entry.registration_start)}"
            )
    raise SienaError(f"seizure {entry.number}: {entry.file} matches none of {sorted(headers)}")


def map_seizures(
    listing: SeizureList, headers: Mapping[str, EdfHeader], starts: Mapping[str, float]
) -> tuple[list[Seizure], list[str]]:
    """The seizures on the timeline, in time order, and notes on how they were mapped."""
    notes: list[str] = []
    seizures = []
    for e in listing.entries:
        name, note = _match_file(e, headers)
        if note:
            notes.append(note)
        header = headers[name]
        start_tod = _tod(header.start)
        if e.registration_start is not None:
            diff = _tod_diff(e.registration_start, start_tod)
            if abs(diff) > START_TOLERANCE_S:
                notes.append(
                    f"seizure {e.number}: registration start {hms(e.registration_start)} differs "
                    f"from {name}'s header start {hms(start_tod)} by {diff:+.0f} s; the header "
                    "is used"
                )
        onsets = [(t - start_tod) % DAY_S for t in e.onsets]
        offsets = [(t - start_tod) % DAY_S for t in e.offsets]
        onset, offset = float(min(onsets)), float(max(offsets))
        for field_name, times, chosen in (
            ("start", e.onsets, "earliest"),
            ("end", e.offsets, "latest"),
        ):
            if len(times) > 1:
                notes.append(
                    f"seizure {e.number}: its {field_name} time lists "
                    f"{', '.join(hms(t) for t in times)}; the {chosen} is used"
                )
        if not onset < header.duration_s:
            raise SienaError(
                f"seizure {e.number} starts at {hms(min(e.onsets))}, after {name} ends at "
                f"{hms(start_tod + header.duration_s)}"
            )
        if not onset < offset <= header.duration_s + START_TOLERANCE_S:
            raise SienaError(
                f"seizure {e.number} ends at {hms(max(e.offsets))}, outside {name} "
                f"({hms(start_tod)} to {hms(start_tod + header.duration_s)}) or before it starts"
            )
        base = starts[name]
        seizures.append(Seizure(name, base + onset, base + offset))
    seizures.sort(key=lambda z: (z.onset_s, z.offset_s))
    return seizures, notes


# --------------------------------------------------------------------------- samples


def read_bipolar(
    path: Path,
    header: EdfHeader,
    pairs: Sequence[tuple[str, str]],
    indices: Mapping[str, int],
    uv_per_count: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """The bipolar channels of one file at 256 Hz in units of ``uv_per_count`` (N2).

    Returns int16 ``(len(pairs), ceil(n / 2))`` and what happened on the way: each
    electrode's scale, the scale factor to the target units and the saturated samples.
    """
    used = sorted({e for pair in pairs for e in pair}, key=lambda e: indices[e])
    rates = {header.fs[indices[e]] for e in used}
    if rates != {SIENA_FS}:
        raise SienaError(f"{path.name}: electrodes sampled at {sorted(rates)} Hz, expected 512 Hz")
    lengths = {header.n_samples[indices[e]] for e in used}
    if len(lengths) != 1:
        raise SienaError(f"{path.name}: electrodes differ in length {sorted(lengths)}")
    n_in = lengths.pop()
    scales = {e: float(header.uv_per_count[indices[e]]) for e in used}
    bad = [e for e, s in scales.items() if not math.isfinite(s) or s <= 0]
    if bad:
        raise SienaError(f"{path.name}: unknown unit or scaling on {', '.join(bad)}")
    n_out = -(-n_in // 2)
    out = np.empty((len(pairs), n_out), dtype=np.int16)
    saturated = []
    try:
        reader = pyedflib.EdfReader(str(path))
    except OSError as exc:
        raise EdfError(f"{path}: cannot open as EDF: {exc}") from exc
    try:
        for row, (a, b) in enumerate(pairs):
            x = (
                np.asarray(reader.readSignal(indices[a], digital=True), dtype=np.float64)
                * scales[a]
            )
            x -= (
                np.asarray(reader.readSignal(indices[b], digital=True), dtype=np.float64)
                * scales[b]
            )
            y = resample_poly(x, 1, 2) / uv_per_count
            if y.size != n_out:
                raise SienaError(f"{path.name}: resampling gave {y.size} samples, not {n_out}")
            y = np.floor(y + 0.5)
            saturated.append(int(np.count_nonzero((y < _INT16[0]) | (y > _INT16[1]))))
            out[row] = np.clip(y, *_INT16)
    finally:
        reader.close()
    info = {
        "file": path.name,
        "samples_512": n_in,
        "samples_256": n_out,
        "uv_per_count": scales,
        "scale_factor": {e: s / uv_per_count for e, s in scales.items()},
        "saturated": dict(zip([f"{a}-{b}" for a, b in pairs], saturated, strict=True)),
    }
    return out, info


# ------------------------------------------------------------------------- one patient


@dataclass(frozen=True)
class SienaCase:
    """One Siena patient after :func:`build_siena_case`: the Phase 1 report's columns."""

    patient: str
    n_files: int
    recorded_h: float
    n_seizures: int
    n_leading: int
    n_scorable: int
    interictal_h: float
    preictal_h: float
    seizures_per_day: float
    included: bool
    reasons: tuple[str, ...]
    scale: dict[str, Any] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "patient": self.patient,
            "n_files": self.n_files,
            "recorded_h": self.recorded_h,
            "n_seizures": self.n_seizures,
            "n_leading": self.n_leading,
            "n_scorable": self.n_scorable,
            "interictal_h": self.interictal_h,
            "preictal_h": self.preictal_h,
            "seizures_per_day": self.seizures_per_day,
            "included": self.included,
            "reasons": list(self.reasons),
            "scale": self.scale,
            "notes": list(self.notes),
        }


def _cache_ok(path: Path, n_channels: int, n_samples: int) -> bool:
    try:
        cached = np.load(path, mmap_mode="r")
    except (OSError, ValueError):
        return False
    return cached.dtype == np.int16 and cached.shape == (n_channels, n_samples)


def _save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        np.save(fh, np.ascontiguousarray(array, dtype=np.int16))
    os.replace(tmp, path)


def build_siena_case(
    patient: str, raw_dir: Path, scfg: Config, cfg: Config, uv_per_count: float
) -> SienaCase:
    """Timeline, raw caches, windows and blocks of one patient, in ``scfg``'s folders.

    ``cfg`` is the run's own config (for provenance); ``uv_per_count`` CHB-MIT's scale.
    Raises :class:`SienaError` (or :class:`MissingChannels`) when the patient is dropped.
    """
    patient_dir = Path(raw_dir) / patient
    listing = parse_seizure_list(patient_dir / SEIZURE_LIST.format(patient=patient))
    if listing.fs is not None and listing.fs != SIENA_FS:
        raise SienaError(f"the seizure list gives {listing.fs:g} Hz, expected 512 Hz")
    paths = {p.name: p for p in _edf_files(patient_dir)}
    if not paths:
        raise SienaError(f"no EDF files in {patient_dir}")
    headers = {name: read_header(path) for name, path in paths.items()}
    pairs = montage_pairs(scfg.data.channels)
    needed = sorted({e for pair in pairs for e in pair})
    indices = {name: find_electrodes(h.labels, needed, paths[name]) for name, h in headers.items()}
    order, starts = place_by_number(headers)
    start_by_name = dict(zip(order, starts, strict=True))
    seizures, notes = map_seizures(listing, headers, start_by_name)

    fs = float(scfg.data.fs)
    interim = Path(scfg.paths.interim) / patient
    timeline_path = interim / "timeline.json"
    previous: dict[str, Segment] = {}
    if timeline_path.is_file():
        try:
            old = Timeline.load(timeline_path)
            if (
                tuple(old.channels) == tuple(scfg.data.channels)
                and old.uv_per_count == uv_per_count
            ):
                previous = {seg.file: seg for seg in old.segments}
        except (OSError, ValueError, KeyError, TypeError, TimelineError):
            previous = {}
    segments, scale_info = [], []
    for name in order:
        header, path = headers[name], paths[name]
        stat = path.stat()
        n_out = -(-max(header.n_samples[i] for i in indices[name].values()) // 2)
        segment = Segment(
            file=name,
            start_s=start_by_name[name],
            n_samples=n_out,
            usable=True,
            header_start=header.start.isoformat(),
            uv_per_count=(uv_per_count,) * len(pairs),
            source_size=stat.st_size,
            source_mtime_ns=stat.st_mtime_ns,
        )
        target = interim / "raw" / f"{segment.stem}.npy"
        old_seg = previous.get(name)
        if (
            old_seg is not None
            and (old_seg.source_size, old_seg.source_mtime_ns, old_seg.n_samples)
            == (segment.source_size, segment.source_mtime_ns, segment.n_samples)
            and _cache_ok(target, len(pairs), n_out)
        ):
            info = {"file": name, "cached": True}
        else:
            samples, info = read_bipolar(path, header, pairs, indices[name], uv_per_count)
            if samples.shape[1] != n_out:
                raise SienaError(f"{name}: {samples.shape[1]} samples at 256 Hz, expected {n_out}")
            _save_npy(target, samples)
            if any(info["saturated"].values()):
                notes.append(f"{name}: samples saturated to int16, by channel {info['saturated']}")
        scale_info.append(info)
        segments.append(segment)
    gaps = []
    for a, b in zip(segments, segments[1:], strict=False):
        end = a.start_s + a.n_samples / fs
        if b.start_s > end:
            gaps.append((end, b.start_s))
    timeline = Timeline(
        case=patient,
        fs=fs,
        channels=tuple(scfg.data.channels),
        origin=headers[order[0]].start.isoformat(),
        uv_per_count=uv_per_count,
        segments=tuple(segments),
        seizures=tuple(seizures),
        gaps=tuple(gaps),
        notes=tuple(notes),
    )
    interim.mkdir(parents=True, exist_ok=True)
    timeline.save(timeline_path)

    params = LabelParams.from_config(scfg)
    flags = seizure_labels(timeline, params)
    blocks = make_blocks(timeline.seizures, flags.scorable_ids, timeline.end_s, params)
    train, stream = build_windows(timeline, flags, params, WindowParams.from_config(scfg), blocks)
    processed = Path(scfg.paths.processed) / patient
    save_windows(processed / "windows.npz", train, stream)
    hop_h = scfg.data.eval_hop_s / 3600.0
    interictal_h = float(np.count_nonzero(stream["label"] == INTERICTAL)) * hop_h
    preictal_h = float(np.count_nonzero(stream["label"] == PREICTAL)) * hop_h
    inclusion = decide_inclusion(
        len(flags.scorable_ids),
        interictal_h,
        len(timeline.seizures),
        timeline.recorded_s,
        replace(params, min_leading_seizures=SIENA_MIN_LEADING),
    )
    save_folds(
        processed / "folds.json",
        patient,
        blocks,
        [],
        meta={
            **provenance(cfg),
            "dataset": "siena",
            "included": inclusion.included,
            "reasons": list(inclusion.reasons),
            "min_leading_seizures": SIENA_MIN_LEADING,
            "note": "no patient-specific folds: the external test trains none (Task 10.4)",
        },
    )
    factors = sorted(
        {round(f, 9) for info in scale_info for f in info.get("scale_factor", {}).values()}
    )
    return SienaCase(
        patient=patient,
        n_files=len(segments),
        recorded_h=timeline.recorded_s / 3600.0,
        n_seizures=len(timeline.seizures),
        n_leading=sum(flags.leading),
        n_scorable=len(flags.scorable_ids),
        interictal_h=interictal_h,
        preictal_h=preictal_h,
        seizures_per_day=inclusion.seizures_per_day,
        included=inclusion.included,
        reasons=inclusion.reasons,
        scale={"target_uv_per_count": uv_per_count, "factors": factors, "files": scale_info},
        notes=tuple(notes),
    )
