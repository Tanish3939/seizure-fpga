"""Tests for seizure.data.timeline (SPEC.md, Task 1.4, N2)."""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

import seizure.data.timeline as timeline_mod
from seizure.data.chbmit_summary import parse_summary_text
from seizure.data.edf_io import EdfError
from seizure.data.timeline import (
    Timeline,
    TimelineError,
    build_timeline,
    case_scale,
    list_edf_files,
    natural_key,
    place_files,
    rescale_int16,
)

CHANNELS = ("FP1-F7", "F7-T7", "FP2-F8", "F8-T8")
LABELS = ["FP1-F7", "F7-T7", "-", "FP2-F8", "F8-T8"]
FS = 256.0
DAY0 = datetime(2076, 11, 6)


def test_natural_key_orders_chbmit_names() -> None:
    names = ["chb02_17.edf", "chb02_16+.edf", "chb02_2.edf", "chb02_16.edf"]
    assert sorted(names, key=natural_key) == [
        "chb02_2.edf",
        "chb02_16.edf",
        "chb02_16+.edf",
        "chb02_17.edf",
    ]
    names = ["chb17c_02.edf", "chb17a_10.edf", "chb17b_57.edf", "chb17a_03.edf"]
    assert sorted(names, key=natural_key) == [
        "chb17a_03.edf",
        "chb17a_10.edf",
        "chb17b_57.edf",
        "chb17c_02.edf",
    ]


def test_list_edf_files_skips_appledouble_and_other_files(tmp_path: Path) -> None:
    for name in ["chb01_10.edf", "chb01_2.edf", "._chb01_2.edf", ".hidden.edf", "notes.txt"]:
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "chb01_03.edf.seizures").write_bytes(b"x")
    (tmp_path / "sub.edf").mkdir()
    assert [p.name for p in list_edf_files(tmp_path)] == ["chb01_2.edf", "chb01_10.edf"]


def test_place_files_across_midnight() -> None:
    starts = {
        "a.edf": datetime(2076, 11, 6, 23, 10, 7),
        "b.edf": datetime(2076, 11, 7, 0, 10, 15),
        "c.edf": datetime(2076, 11, 7, 18, 0, 0),
    }
    placement = place_files(starts, {"a.edf": 3600.0, "b.edf": 3600.0, "c.edf": 60.0})
    assert placement.order == ("a.edf", "b.edf", "c.edf")
    assert placement.starts == (0.0, 3608.0, 67793.0)
    assert placement.origin == starts["a.edf"]
    assert placement.notes == ()


def test_place_files_trusts_header_times_over_names() -> None:
    # chb03_25 was recorded before chb03_24.
    starts = {
        "x_23.edf": datetime(2075, 9, 3, 14, 38, 45),
        "x_24.edf": datetime(2075, 9, 3, 16, 39, 5),
        "x_25.edf": datetime(2075, 9, 3, 15, 38, 57),
    }
    placement = place_files(starts, dict.fromkeys(starts, 3600.0))
    assert placement.order == ("x_23.edf", "x_25.edf", "x_24.edf")
    assert placement.starts == (0.0, 3612.0, 7220.0)
    (note,) = placement.notes
    assert "x_25.edf" in note and "x_24.edf" in note


def test_place_files_rejects_overlaps_and_ties() -> None:
    starts = {"a.edf": DAY0, "b.edf": DAY0 + timedelta(seconds=30)}
    with pytest.raises(TimelineError, match="overlap"):
        place_files(starts, {"a.edf": 60.0, "b.edf": 60.0})
    with pytest.raises(TimelineError, match="same time"):
        place_files({"a.edf": DAY0, "b.edf": DAY0}, {"a.edf": 1.0, "b.edf": 1.0})
    with pytest.raises(TimelineError, match="no files"):
        place_files({}, {})


def test_case_scale_is_the_mode_with_first_seen_ties() -> None:
    assert case_scale([0.39, 0.39, 0.78, 0.39, 0.78]) == 0.39
    assert case_scale([0.78, 0.39]) == 0.78
    assert case_scale([]) is None


def test_rescale_rounds_half_up_and_saturates() -> None:
    samples = np.array([[-3, -1, 1, 3], [30000, -30000, 5, -5]], dtype=np.int16)
    out = rescale_int16(samples, np.array([0.5, 2.0]))
    assert out.dtype == np.int16
    np.testing.assert_array_equal(out, [[-1, 0, 1, 2], [32767, -32768, 10, -10]])


# -- build_timeline on synthetic EDF files -------------------------------------------------


def _summary(entries: list[tuple[str, str | None, list[tuple[int, int]]]], case: str = "chb90"):
    lines = ["Data Sampling Rate: 256 Hz", "Channels in EDF Files:"]
    lines += [f"Channel {i}: {name}" for i, name in enumerate(LABELS, 1)]
    for name, start, seizures in entries:
        lines += ["", f"File Name: {name}"]
        if start is not None:
            lines.append(f"File Start Time: {start}")
        lines.append(f"Number of Seizures in File: {len(seizures)}")
        for onset, offset in seizures:
            lines += [f"Seizure Start Time: {onset} seconds", f"Seizure End Time: {offset} seconds"]
    return parse_summary_text("\n".join(lines) + "\n", case)


@pytest.fixture
def case_dir(tmp_path: Path, write_edf, rng) -> tuple[Path, dict[str, np.ndarray]]:
    """Four files: one before midnight, one with a seizure, one missing F8-T8, one next day."""
    raw = tmp_path / "raw" / "chb90"
    data = {}
    plan = [
        ("chb90_01.edf", datetime(2076, 11, 6, 23, 58, 0), LABELS, 60),
        ("chb90_02.edf", datetime(2076, 11, 6, 23, 59, 7), LABELS, 120),
        ("chb90_03.edf", datetime(2076, 11, 7, 0, 1, 15), ["FP1-F7", "F7-T7", "FP2-F8"], 60),
        ("chb90_04.edf", datetime(2076, 11, 7, 6, 0, 0), LABELS, 60),
    ]
    for name, start, labels, seconds in plan:
        values = rng.integers(-2000, 2000, size=(len(labels), int(seconds * FS)))
        write_edf(raw / name, labels, values, start)
        data[name] = values
    return raw, data


def _build(raw: Path, summary, cache: Path | None, **kwargs) -> Timeline:
    return build_timeline(
        "chb90",
        list_edf_files(raw),
        summary,
        channels=CHANNELS,
        fs=FS,
        raw_cache_dir=cache,
        **kwargs,
    )


def test_build_timeline(case_dir, tmp_path: Path) -> None:
    raw, data = case_dir
    summary = _summary(
        [
            ("chb90_01.edf", "23:58:00", []),
            ("chb90_02.edf", "23:59:12", [(30, 50)]),  # 5 s off the header: logged
            ("chb90_03.edf", "24:01:15", [(10, 20)]),  # hour 24 = the header's 00:01:15
            ("chb90_04.edf", "06:00:00", []),
        ]
    )
    cache = tmp_path / "interim" / "raw"
    tl = _build(raw, summary, cache)
    assert [s.file for s in tl.segments] == [f"chb90_0{i}.edf" for i in range(1, 5)]
    assert [s.start_s for s in tl.segments] == [0.0, 67.0, 195.0, 21720.0]
    assert [s.n_samples for s in tl.segments] == [15360, 30720, 15360, 15360]
    assert [s.usable for s in tl.segments] == [True, True, False, True]
    assert tl.segments[2].missing_channels == ("F8-T8",)
    assert tl.gaps == ((60.0, 67.0), (187.0, 195.0), (255.0, 21720.0))
    assert [(z.onset_s, z.offset_s) for z in tl.seizures] == [(97.0, 117.0), (205.0, 215.0)]
    assert tl.recorded_s == 300.0 and tl.usable_s == 240.0
    assert tl.uv_per_count == pytest.approx(1600 / 4095)
    assert tl.origin == "2076-11-06T23:58:00"
    notes = "\n".join(tl.notes)
    assert "chb90_02.edf: summary start 23:59:12 differs from the EDF header" in notes
    assert "+5 s" in notes
    assert "chb90_03.edf" not in notes.split("dropped")[0]  # hour 24 matches the header
    assert "1 file(s) dropped for missing channels: chb90_03.edf (F8-T8)" in notes
    for index, segment in enumerate(tl.segments):
        path = cache / f"{segment.stem}.npy"
        if not segment.usable:
            assert not path.exists()
            continue
        cached = np.load(path)
        assert cached.dtype == np.int16
        np.testing.assert_array_equal(cached, data[segment.file][[0, 1, 3, 4]])
        assert tl.cache_path(cache, index) == path


def test_timeline_json_round_trip(case_dir, tmp_path: Path) -> None:
    raw, _ = case_dir
    summary = _summary([(f"chb90_0{i}.edf", None, []) for i in range(1, 5)])
    tl = _build(raw, summary, None)
    path = tmp_path / "timeline.json"
    tl.save(path)
    assert Timeline.load(path) == tl
    assert "4 file(s) have no start time in the summary" in "\n".join(tl.notes)


def test_n2_rescales_files_off_the_case_scale(tmp_path: Path, write_edf) -> None:
    raw = tmp_path / "raw" / "chb90"
    plain = (-800.0, 800.0, -2048, 2047)
    double = (-1600.0, 1600.0, -2048, 2047)  # twice the microvolts per count
    values = np.tile(np.array([[-3, -1, 0, 1, 1000, -1500]]), (5, 256))
    for i, scale in enumerate([plain, plain, double], 1):
        start = DAY0 + timedelta(minutes=10 * i)
        write_edf(raw / f"chb90_0{i}.edf", LABELS, values, start, scales=[scale] * 5)
    summary = _summary([(f"chb90_0{i}.edf", None, []) for i in range(1, 4)])
    tl = _build(raw, summary, tmp_path / "cache")
    assert tl.uv_per_count == pytest.approx(1600 / 4095)
    assert tl.segments[0].rescale is None
    assert tl.segments[2].rescale == pytest.approx((2.0,) * 4)
    assert any("chb90_03.edf" in n and "rescaled" in n for n in tl.notes)
    cached = np.load(tmp_path / "cache" / "chb90_03.npy")
    np.testing.assert_array_equal(cached, values[[0, 1, 3, 4]] * 2)


def test_unlisted_files_need_proof_they_are_seizure_free(case_dir) -> None:
    raw, _ = case_dir
    summary = _summary([("chb90_02.edf", None, [(30, 50)])])
    others = ["chb90_01.edf", "chb90_03.edf", "chb90_04.edf"]
    with pytest.raises(TimelineError, match="no proof"):
        _build(raw, summary, None, unlisted_seizure_free=others[:2])
    tl = _build(raw, summary, None, unlisted_seizure_free=others)
    assert len(tl.seizures) == 1
    assert any("treated as seizure-free" in n for n in tl.notes)


def test_listed_files_must_exist(case_dir) -> None:
    raw, _ = case_dir
    entries = [(f"chb90_0{i}.edf", None, []) for i in range(1, 6)]
    with pytest.raises(TimelineError, match="not on disk.*chb90_05.edf"):
        _build(raw, _summary(entries), None)


def test_seizure_past_the_file_end_is_an_error(case_dir) -> None:
    raw, _ = case_dir
    entries = [(f"chb90_0{i}.edf", None, []) for i in range(1, 5)]
    entries[0] = ("chb90_01.edf", None, [(30, 90)])  # the file lasts 60 s
    with pytest.raises(TimelineError, match="after the file"):
        _build(raw, _summary(entries), None)


def test_wrong_rate_is_an_error(tmp_path: Path, write_edf) -> None:
    raw = tmp_path / "raw" / "chb90"
    write_edf(raw / "chb90_01.edf", LABELS, np.zeros((5, 512)), DAY0, fs=512)
    with pytest.raises(EdfError, match="expected 256"):
        _build(raw, _summary([("chb90_01.edf", None, [])]), None)


def test_caches_are_reused_until_the_source_changes(
    case_dir, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw, data = case_dir
    summary = _summary([(f"chb90_0{i}.edf", None, []) for i in range(1, 5)])
    cache = tmp_path / "cache"
    first = _build(raw, summary, cache)
    calls: list[str] = []
    real = timeline_mod.read_channels

    def counting(path, *args, **kwargs):
        calls.append(Path(path).name)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(timeline_mod, "read_channels", counting)
    second = _build(raw, summary, cache, previous=first)
    assert calls == []
    assert second == first
    target = raw / "chb90_04.edf"
    stat = target.stat()
    os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    (cache / "chb90_01.npy").unlink()
    _build(raw, summary, cache, previous=second)
    assert sorted(calls) == ["chb90_01.edf", "chb90_04.edf"]
    np.testing.assert_array_equal(
        np.load(cache / "chb90_01.npy"), data["chb90_01.edf"][[0, 1, 3, 4]]
    )
