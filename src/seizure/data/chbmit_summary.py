"""Parse CHB-MIT ``chbNN-summary.txt`` files (SPEC.md, Task 1.2).

A summary lists the EDF files of one case in recording order, each with its start and
end time of day and its seizures in seconds from the file start, plus the channel
lists in force. The release uses several formats, all handled here:

- ``Seizure Start Time: 2996 seconds`` and ``Seizure 1 Start Time: 2996 seconds``, with
  any amount of space before the number;
- ``Channels in EDF Files:`` (the first list) and later ``Channels changed:`` blocks,
  which apply to the files listed after them; ``-`` marks an unused channel slot;
- files with no ``File Start Time`` / ``File End Time`` (all of chb24);
- times of day whose hour is 24 or more, for recordings that run past midnight.

Starts and ends are paired by position. A seizure number that does not match its
position (chb09_08.edf ends its second seizure with "Seizure 1 End Time") is kept as a
warning on the summary. Anything else unexpected is an error, so a format change in a
new release cannot pass silently.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "CaseSummary",
    "ChannelBlock",
    "FileEntry",
    "SummaryError",
    "hms_to_seconds",
    "parse_summary",
    "parse_summary_text",
]


class SummaryError(ValueError):
    """A summary file that does not follow any known format."""


@dataclass(frozen=True)
class FileEntry:
    """One ``File Name:`` record. Seizure times are seconds from the file start."""

    name: str
    start_hms: str | None
    end_hms: str | None
    seizures: tuple[tuple[int, int], ...]
    channels: tuple[str, ...]

    @property
    def start_s(self) -> int | None:
        """Start as seconds after midnight; may exceed 86,400 (hours above 23)."""
        return None if self.start_hms is None else hms_to_seconds(self.start_hms)

    @property
    def end_s(self) -> int | None:
        return None if self.end_hms is None else hms_to_seconds(self.end_hms)


@dataclass(frozen=True)
class ChannelBlock:
    """A channel list and the first file it applies to (``None`` if no file follows)."""

    channels: tuple[str, ...]
    changed: bool  # False for the first list, True for a "Channels changed:" block
    first_file: str | None


@dataclass(frozen=True)
class CaseSummary:
    case: str
    fs: float | None
    channel_blocks: tuple[ChannelBlock, ...]
    files: tuple[FileEntry, ...]
    warnings: tuple[str, ...] = ()

    def file(self, name: str) -> FileEntry:
        for entry in self.files:
            if entry.name == name:
                return entry
        raise KeyError(f"{self.case} summary has no file {name}")

    @property
    def n_seizures(self) -> int:
        return sum(len(entry.seizures) for entry in self.files)


_HMS = re.compile(r"(\d+):(\d{1,2}):(\d{1,2})")
_FS = re.compile(r"Data Sampling Rate:\s*([0-9.]+)\s*Hz", re.IGNORECASE)
_CHANNEL = re.compile(r"Channel\s+(\d+)\s*:\s*(.*)", re.IGNORECASE)
_FILE = re.compile(r"File Name:\s*(\S+)", re.IGNORECASE)
_START = re.compile(r"File Start Time:\s*(\S+)", re.IGNORECASE)
_END = re.compile(r"File End Time:\s*(\S+)", re.IGNORECASE)
_COUNT = re.compile(r"Number of Seizures in File:\s*(\d+)", re.IGNORECASE)
_SEIZURE = re.compile(
    r"Seizure(?:\s+(\d+))?\s+(Start|End)\s+Time\s*:\s*(\d+)\s*(?:seconds?|s)?", re.IGNORECASE
)
_FIRST_LIST = re.compile(r"Channels in EDF Files\s*:", re.IGNORECASE)
_CHANGED = re.compile(r"Channels changed\s*:", re.IGNORECASE)
_RULE = re.compile(r"\*+")
_CASE_FROM_NAME = re.compile(r"(chb\d{2})-summary\.txt", re.IGNORECASE)


def hms_to_seconds(text: str) -> int:
    """``"h:mm:ss"`` to seconds. Hours may exceed 23; minutes and seconds may not exceed 59."""
    match = _HMS.fullmatch(text.strip())
    if not match:
        raise SummaryError(f"not a time of day h:mm:ss: {text!r}")
    hours, minutes, seconds = (int(g) for g in match.groups())
    if minutes > 59 or seconds > 59:
        raise SummaryError(f"minutes or seconds out of range in {text!r}")
    return hours * 3600 + minutes * 60 + seconds


def parse_summary(path: str | Path) -> CaseSummary:
    """Parse one ``chbNN-summary.txt`` file."""
    path = Path(path)
    match = _CASE_FROM_NAME.fullmatch(path.name)
    case = match.group(1).lower() if match else path.stem.split("-")[0]
    return parse_summary_text(path.read_text(encoding="utf-8", errors="strict"), case)


def parse_summary_text(text: str, case: str) -> CaseSummary:
    """Parse the text of a summary file; ``case`` names the case (e.g. ``chb01``)."""
    parser = _Parser(case)
    for lineno, raw in enumerate(text.splitlines(), 1):
        try:
            parser.feed(raw.strip())
        except SummaryError as exc:
            raise SummaryError(f"{case} summary line {lineno}: {exc} ({raw.strip()!r})") from exc
    return parser.finish()


class _Parser:
    def __init__(self, case: str) -> None:
        self.case = case
        self.fs: float | None = None
        self.blocks: list[dict] = []  # {"channels": [...], "changed": bool, "first_file": ...}
        self.files: list[FileEntry] = []
        self.names: set[str] = set()
        self.current: dict | None = None  # the file being read
        self.in_channels = False
        self.warnings: list[str] = []

    # -- lines -----------------------------------------------------------------------

    def feed(self, line: str) -> None:
        if not line or _RULE.fullmatch(line):
            return
        if match := _FS.fullmatch(line):
            self.fs = float(match.group(1))
            self.in_channels = False
            return
        if _FIRST_LIST.fullmatch(line) or _CHANGED.fullmatch(line):
            self._close_file()
            self.blocks.append(
                {"channels": [], "changed": bool(_CHANGED.fullmatch(line)), "first_file": None}
            )
            self.in_channels = True
            return
        if match := _CHANNEL.fullmatch(line):
            if not self.in_channels:
                raise SummaryError("channel line outside a channel list")
            number, name = int(match.group(1)), match.group(2).strip()
            channels = self.blocks[-1]["channels"]
            if number != len(channels) + 1:
                raise SummaryError(f"channel {number} follows channel {len(channels)}")
            channels.append(name or "-")
            return
        self.in_channels = False
        if match := _FILE.fullmatch(line):
            self._close_file()
            name = match.group(1)
            if name in self.names:
                raise SummaryError(f"file {name} is listed twice")
            self.names.add(name)
            if self.blocks and self.blocks[-1]["first_file"] is None:
                self.blocks[-1]["first_file"] = name
            self.current = {
                "name": name,
                "start": None,
                "end": None,
                "count": None,
                "starts": [],
                "ends": [],
                "numbers": [],
            }
            return
        if self.current is None:
            raise SummaryError("file detail before any 'File Name:' line")
        if match := _START.fullmatch(line):
            hms_to_seconds(match.group(1))  # validates
            self._set("start", match.group(1))
        elif match := _END.fullmatch(line):
            hms_to_seconds(match.group(1))
            self._set("end", match.group(1))
        elif match := _COUNT.fullmatch(line):
            self._set("count", int(match.group(1)))
        elif match := _SEIZURE.fullmatch(line):
            number, kind, seconds = match.group(1), match.group(2).lower(), int(match.group(3))
            if kind == "start":
                if len(self.current["starts"]) != len(self.current["ends"]):
                    raise SummaryError("seizure start without the previous seizure's end")
                self.current["starts"].append(seconds)
                self.current["numbers"].append(None if number is None else int(number))
            else:
                if len(self.current["ends"]) != len(self.current["starts"]) - 1:
                    raise SummaryError("seizure end without its start")
                index = len(self.current["ends"])
                start_number = self.current["numbers"][index]
                end_number = None if number is None else int(number)
                if end_number != start_number:
                    self.warnings.append(
                        f"{self.current['name']}: 'Seizure {end_number} End Time' closes "
                        f"seizure {start_number if start_number is not None else index + 1}; "
                        "paired by position"
                    )
                self.current["ends"].append(seconds)
        else:
            raise SummaryError("unrecognised line")

    def _set(self, key: str, value: object) -> None:
        assert self.current is not None
        if self.current[key] is not None:
            raise SummaryError(f"second '{key}' entry for {self.current['name']}")
        self.current[key] = value

    # -- records ---------------------------------------------------------------------

    def _close_file(self) -> None:
        cur = self.current
        if cur is None:
            return
        self.current = None
        name = cur["name"]
        if cur["count"] is None:
            raise SummaryError(f"{name} has no 'Number of Seizures in File' line")
        if len(cur["starts"]) != len(cur["ends"]):
            raise SummaryError(f"{name}: a seizure has a start but no end")
        if len(cur["starts"]) != cur["count"]:
            raise SummaryError(
                f"{name} declares {cur['count']} seizures but lists {len(cur['starts'])}"
            )
        numbers = cur["numbers"]
        if any(n is not None for n in numbers) and numbers != list(range(1, len(numbers) + 1)):
            self.warnings.append(f"{name}: seizures are numbered {numbers}; paired by position")
        seizures = tuple(zip(cur["starts"], cur["ends"], strict=True))
        for onset, offset in seizures:
            if offset < onset:
                raise SummaryError(f"{name}: seizure ends at {offset} s, before onset {onset} s")
        if any(b[0] < a[1] for a, b in zip(seizures, seizures[1:], strict=False)):
            raise SummaryError(f"{name}: seizures overlap or are out of order")
        channels = tuple(self.blocks[-1]["channels"]) if self.blocks else ()
        self.files.append(FileEntry(name, cur["start"], cur["end"], seizures, channels))

    def finish(self) -> CaseSummary:
        self._close_file()
        blocks = tuple(
            ChannelBlock(tuple(b["channels"]), b["changed"], b["first_file"]) for b in self.blocks
        )
        for block in blocks:
            if not block.channels:
                raise SummaryError(f"{self.case}: a channel list has no channels")
        return CaseSummary(self.case, self.fs, blocks, tuple(self.files), tuple(self.warnings))
