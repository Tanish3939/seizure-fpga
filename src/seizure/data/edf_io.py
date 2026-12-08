"""Raw int16 EDF reading with pyedflib and channel selection by name (SPEC.md, Task 1.3, N2).

Samples are the EDF digital values (``readSignal(i, digital=True)``), never converted
to physical units. The microvolts per count of each selected channel comes from the
header, ``(physical max - physical min) / (digital max - digital min)``, so a caller can
apply N2's per-case rescaling rule.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pyedflib

__all__ = [
    "EdfError",
    "EdfHeader",
    "MissingChannels",
    "match_channels",
    "normalise_label",
    "read_channels",
    "read_header",
]

#: Physical dimensions accepted, with their factor to microvolts.
_UNIT_TO_UV = {"uv": 1.0, "µv": 1.0, "μv": 1.0, "mv": 1e3, "v": 1e6}

INT16_MIN, INT16_MAX = -32768, 32767


class EdfError(ValueError):
    """An EDF file this pipeline cannot use as it is (wrong rate, unknown unit, ...)."""


class MissingChannels(EdfError):
    """A configured channel is not in the file. The caller drops the file and logs it."""

    def __init__(self, path: str | Path, missing: Sequence[str]) -> None:
        self.path = Path(path)
        self.missing = tuple(missing)
        super().__init__(f"{self.path.name}: missing channel(s) {', '.join(self.missing)}")


@dataclass(frozen=True)
class EdfHeader:
    path: Path
    labels: tuple[str, ...]
    fs: tuple[float, ...]
    n_samples: tuple[int, ...]
    start: datetime
    duration_s: float
    uv_per_count: tuple[float, ...]  # NaN where the unit is unknown or the scaling degenerate

    def channel_scales(self, names: Sequence[str]) -> np.ndarray:
        """Microvolts per count of each configured channel (raises like :func:`match_channels`)."""
        indices = match_channels(self.labels, names, self.path)
        scales = np.array([self.uv_per_count[i] for i in indices], dtype=np.float64)
        if not np.all(np.isfinite(scales)):
            raise EdfError(f"{self.path.name}: unknown unit or scaling on a selected channel")
        return scales


def normalise_label(name: str) -> str:
    """Labels and configured names are compared after stripping, case-insensitively."""
    return name.strip().upper()


def match_channels(labels: Sequence[str], names: Sequence[str], path: str | Path = "") -> list[int]:
    """Index in ``labels`` of each configured name.

    Matching ignores case and surrounding space. Labels named ``-`` (unused slots) never
    match. When a label repeats, the first one wins. Raises :class:`MissingChannels`
    listing every configured name that has no match.
    """
    first: dict[str, int] = {}
    for index, label in enumerate(labels):
        key = normalise_label(label)
        if key in ("", "-"):
            continue
        first.setdefault(key, index)
    missing = [name for name in names if normalise_label(name) not in first]
    if missing:
        raise MissingChannels(path, missing)
    return [first[normalise_label(name)] for name in names]


def read_header(path: str | Path) -> EdfHeader:
    """Labels, rates, lengths and start time, without reading samples."""
    path = Path(path)
    with _open(path) as reader:
        return _header(path, reader)


def read_channels(
    path: str | Path, names: Sequence[str], fs: float
) -> tuple[np.ndarray, np.ndarray, datetime]:
    """Read the configured channels as raw digital values.

    Returns ``(samples, uv_per_count, start)``: an int16 array ``[n_ch, n_samples]`` in
    the order of ``names``, the microvolts per count of each of those channels, and the
    file's start time from the header. Every channel in the file must be sampled at
    ``fs`` (Task 1.3 asserts 256 Hz, the config's ``data.fs``).
    """
    path = Path(path)
    with _open(path) as reader:
        header = _header(path, reader)
        _check_rates(header, fs)
        indices = match_channels(header.labels, names, path)
        lengths = {header.n_samples[i] for i in indices}
        if len(lengths) != 1:
            raise EdfError(f"{path.name}: selected channels differ in length {sorted(lengths)}")
        samples = np.empty((len(indices), lengths.pop()), dtype=np.int16)
        uv_per_count = np.empty(len(indices), dtype=np.float64)
        for row, index in enumerate(indices):
            digital = np.asarray(reader.readSignal(index, digital=True))
            if digital.size and (digital.min() < INT16_MIN or digital.max() > INT16_MAX):
                raise EdfError(f"{path.name}: channel {header.labels[index]} exceeds int16")
            samples[row] = digital
            uv_per_count[row] = _uv_per_count(reader, index, path)
    return samples, uv_per_count, header.start


def _open(path: Path) -> pyedflib.EdfReader:
    try:
        return pyedflib.EdfReader(str(path))
    except OSError as exc:
        raise EdfError(f"{path}: cannot open as EDF: {exc}") from exc


def _header(path: Path, reader: pyedflib.EdfReader) -> EdfHeader:
    labels = tuple(reader.getSignalLabels())
    scales = []
    for index in range(len(labels)):
        try:
            scales.append(_uv_per_count(reader, index, path))
        except EdfError:
            scales.append(float("nan"))
    return EdfHeader(
        path=path,
        labels=labels,
        fs=tuple(float(f) for f in reader.getSampleFrequencies()),
        n_samples=tuple(int(n) for n in reader.getNSamples()),
        start=reader.getStartdatetime(),
        duration_s=float(reader.getFileDuration()),
        uv_per_count=tuple(scales),
    )


def _check_rates(header: EdfHeader, fs: float) -> None:
    wrong = sorted({f for f in header.fs if f != fs})
    if wrong:
        raise EdfError(f"{header.path.name}: channels sampled at {wrong} Hz, expected {fs} Hz")


def _uv_per_count(reader: pyedflib.EdfReader, index: int, path: Path) -> float:
    unit = reader.getPhysicalDimension(index).strip().lower()
    if unit not in _UNIT_TO_UV:
        raise EdfError(f"{path.name}: unknown physical dimension {unit!r}")
    span_phys = reader.getPhysicalMaximum(index) - reader.getPhysicalMinimum(index)
    span_dig = reader.getDigitalMaximum(index) - reader.getDigitalMinimum(index)
    if span_dig <= 0 or span_phys == 0:
        raise EdfError(f"{path.name}: degenerate scaling for channel {index}")
    return float(span_phys) / float(span_dig) * _UNIT_TO_UV[unit]
