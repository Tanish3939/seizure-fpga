"""Tests for seizure.data.chbmit_summary on fixture snippets (SPEC.md, Task 1.2)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from seizure.data.chbmit_summary import (
    SummaryError,
    hms_to_seconds,
    parse_summary,
    parse_summary_text,
)


@pytest.fixture(scope="module")
def fixtures(repo_root: Path) -> Path:
    return repo_root / "tests" / "fixtures" / "chbmit"


def _parse(fixtures: Path, name: str, case: str = "chb90"):
    return parse_summary_text((fixtures / name).read_text(encoding="utf-8"), case)


def test_unnumbered_seizure_lines(fixtures: Path) -> None:
    summary = _parse(fixtures, "summary_unnumbered.txt")
    assert summary.fs == 256.0
    assert [f.name for f in summary.files] == ["chb90_01.edf", "chb90_02.edf", "chb90_03.edf"]
    assert summary.files[0].seizures == ()
    assert summary.files[1].seizures == ((2996, 3036),)
    assert summary.files[2].seizures == ((120, 160), (3000, 3050))
    assert summary.n_seizures == 3
    assert summary.warnings == ()


def test_hours_past_midnight(fixtures: Path) -> None:
    summary = _parse(fixtures, "summary_unnumbered.txt")
    second, third = summary.files[1], summary.files[2]
    assert second.end_hms == "24:10:07"
    assert second.end_s == 24 * 3600 + 10 * 60 + 7
    assert third.start_s == 10 * 60 + 15  # the next day, as written


def test_repeated_channel_names_are_kept_in_order(fixtures: Path) -> None:
    summary = _parse(fixtures, "summary_unnumbered.txt")
    (block,) = summary.channel_blocks
    assert block.channels.count("T8-P8") == 2
    assert block.changed is False
    assert block.first_file == "chb90_01.edf"
    assert all(f.channels == block.channels for f in summary.files)


def test_numbered_seizure_lines_with_extra_spaces(fixtures: Path) -> None:
    summary = _parse(fixtures, "summary_numbered.txt", "chb91")
    assert [f.name for f in summary.files] == ["chb91_15.edf", "chb91_16.edf", "chb91_16+.edf"]
    assert summary.file("chb91_16.edf").seizures == ((130, 212),)
    assert summary.file("chb91_16+.edf").seizures == ((1862, 1963), (2972, 3053))
    assert summary.file("chb91_15.edf").end_s == 9 * 3600 + 31 * 60 + 38  # single-digit hour
    assert summary.warnings == ()


def test_channels_changed_blocks_apply_to_later_files(fixtures: Path) -> None:
    summary = _parse(fixtures, "summary_channels_changed.txt", "chb92")
    first, changed, back = summary.channel_blocks
    assert first.channels == ("FP1-F7", "F7-T7", "-", "FP2-F8", "F8-T8")
    assert (first.changed, changed.changed, back.changed) == (False, True, True)
    assert changed.channels == ("F7-CS2", "T7-CS2", "-", "01", "FP2-CS2")
    assert (first.first_file, changed.first_file, back.first_file) == (
        "chb92_01.edf",
        "chb92_02.edf",
        "chb92_04.edf",
    )
    by_name = {f.name: f.channels for f in summary.files}
    assert by_name["chb92_01.edf"] == first.channels
    assert by_name["chb92_02.edf"] == by_name["chb92_03.edf"] == changed.channels
    assert by_name["chb92_04.edf"] == back.channels


def test_missing_start_and_end_times(fixtures: Path) -> None:
    summary = _parse(fixtures, "summary_no_times.txt", "chb93")
    assert all(f.start_hms is None and f.end_hms is None for f in summary.files)
    assert all(f.start_s is None and f.end_s is None for f in summary.files)
    assert summary.file("chb93_01.edf").seizures == ((480, 505), (2451, 2476))


def test_numbering_slip_is_paired_by_position_with_a_warning(fixtures: Path) -> None:
    summary = _parse(fixtures, "summary_numbering_slip.txt", "chb94")
    assert summary.files[0].seizures == ((2951, 3030), (9196, 9267))
    (warning,) = summary.warnings
    assert "chb94_08.edf" in warning and "paired by position" in warning


def test_parse_summary_reads_the_case_from_the_file_name(fixtures: Path, tmp_path: Path) -> None:
    path = tmp_path / "chb93-summary.txt"
    shutil.copy(fixtures / "summary_no_times.txt", path)
    summary = parse_summary(path)
    assert summary.case == "chb93"
    with pytest.raises(KeyError):
        summary.file("chb93_02.edf")


@pytest.mark.parametrize(
    ("text", "seconds"),
    [("0:00:00", 0), ("11:42:54", 42174), ("9:31:38", 34298), ("24:22:17", 87737)],
)
def test_hms_to_seconds(text: str, seconds: int) -> None:
    assert hms_to_seconds(text) == seconds


@pytest.mark.parametrize("text", ["11:42", "11:60:00", "11:00:60", "a:b:c", "-1:00:00"])
def test_hms_to_seconds_rejects_bad_times(text: str) -> None:
    with pytest.raises(SummaryError):
        hms_to_seconds(text)


HEADER = "Channels in EDF Files:\nChannel 1: FP1-F7\n\n"


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("File Name: a.edf\nNumber of Seizures in File: 1\n", "declares 1 seizures but lists 0"),
        (
            "File Name: a.edf\nNumber of Seizures in File: 0\n"
            "Seizure Start Time: 10 seconds\nSeizure End Time: 20 seconds\n",
            "declares 0 seizures but lists 1",
        ),
        ("File Name: a.edf\n", "no 'Number of Seizures in File' line"),
        (
            "File Name: a.edf\nNumber of Seizures in File: 1\n"
            "Seizure Start Time: 20 seconds\nSeizure End Time: 10 seconds\n",
            "before onset",
        ),
        (
            "File Name: a.edf\nNumber of Seizures in File: 2\n"
            "Seizure 1 Start Time: 10 seconds\nSeizure 1 End Time: 50 seconds\n"
            "Seizure 2 Start Time: 40 seconds\nSeizure 2 End Time: 60 seconds\n",
            "overlap",
        ),
        (
            "File Name: a.edf\nNumber of Seizures in File: 1\nSeizure End Time: 10 seconds\n",
            "end without its start",
        ),
        (
            "File Name: a.edf\nNumber of Seizures in File: 2\n"
            "Seizure Start Time: 10 seconds\nSeizure Start Time: 20 seconds\n",
            "start without the previous seizure's end",
        ),
        (
            "File Name: a.edf\nNumber of Seizures in File: 0\n\n"
            "File Name: a.edf\nNumber of Seizures in File: 0\n",
            "listed twice",
        ),
        ("File Name: a.edf\nFile Start Time: 10:00\nNumber of Seizures in File: 0\n", "h:mm:ss"),
        (
            "File Name: a.edf\nFile Start Time: 10:00:00\nFile Start Time: 10:00:00\n"
            "Number of Seizures in File: 0\n",
            "second 'start'",
        ),
        ("File Name: a.edf\nNumber of Seizures in File: 0\nRecording paused\n", "unrecognised"),
        ("Number of Seizures in File: 0\n", "before any 'File Name:'"),
        ("Channel 3: F7-T7\n", "channel 3 follows channel 1"),
        ("File Name: a.edf\nNumber of Seizures in File: 0\nChannel 2: F7-T7\n", "outside"),
    ],
)
def test_malformed_summaries_raise(body: str, message: str) -> None:
    with pytest.raises(SummaryError, match=message):
        parse_summary_text(HEADER + body, "chb99")


def test_errors_name_the_line(tmp_path: Path) -> None:
    with pytest.raises(SummaryError, match="line 4"):
        parse_summary_text(HEADER + "Something else\n", "chb99")
