"""Task 10.4: Siena's seizure lists, files, channels and samples as Phase 1 cases.

The two seizure lists under ``tests/fixtures/siena`` are real (CC BY 4.0, credited there);
the expected values below were read off them by hand. Everything else is synthetic.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.signal import resample_poly

from seizure.config import load_config
from seizure.data.edf_io import EdfHeader, MissingChannels, read_header
from seizure.data.siena import (
    SeizureEntry,
    SienaError,
    build_siena_case,
    electrode_key,
    find_electrodes,
    map_seizures,
    montage_pairs,
    parse_seizure_list,
    parse_seizure_list_text,
    place_by_number,
    read_bipolar,
)
from seizure.data.timeline import Timeline
from seizure.data.windows import load_windows

FIXTURES = Path(__file__).parents[1] / "fixtures" / "siena"
#: Siena's EEG scale: ±4096 µV over the int16 range, 0.125 µV per count.
SIENA_SCALE = (-4096.0, 4095.875, -32768, 32767)


def t(text: str) -> int:
    """``hh.mm.ss`` as seconds of the day, to keep the expected values readable."""
    h, m, s = (int(part) for part in text.split("."))
    return h * 3600 + m * 60 + s


# ---------------------------------------------------------------------- the parser


def test_pn01_read_by_hand() -> None:
    """One file name and registration, given before two seizures; ``Start time:`` lines;
    a time with colons; a recording that runs past midnight."""
    listing = parse_seizure_list(FIXTURES / "Seizures-list-PN01.txt")
    assert (listing.patient, listing.fs) == ("PN01", 512.0)
    reg = (t("19.00.44"), t("08.29.41"))
    assert listing.entries == (
        SeizureEntry(1, 43, "PN01.edf", *reg, (t("21.51.02"),), (t("21.51.56"),)),
        SeizureEntry(2, 47, "PN01.edf", *reg, (t("07.53.17"),), (t("07.54.31"),)),
    )


def test_pn12_read_by_hand() -> None:
    """``16:13.23``; seizure 2 repeats its file name without registration lines; trailing
    spaces; ``Seizure end time:18.43.54``."""
    listing = parse_seizure_list(FIXTURES / "Seizures-list-PN12.txt")
    assert (listing.patient, listing.fs) == ("PN12", 512.0)
    first = (t("15.51.31"), t("18.34.25"))
    assert listing.entries == (
        SeizureEntry(1, 40, "PN12-1.2.edf", *first, (t("16.13.23"),), (t("16.14.26"),)),
        SeizureEntry(2, 48, "PN12-1.2.edf", *first, (t("18.31.01"),), (t("18.32.09"),)),
        SeizureEntry(
            3, 55, "PN12-3.edf", t("08.42.35"), t("09.15.44"), (t("08.55.27"),), (t("08.57.03"),)
        ),
        SeizureEntry(
            4, 64, "PN12-4.edf", t("15.59.19"), t("18.49.13"), (t("18.42.51"),), (t("18.43.54"),)
        ),
    )


def test_fields_with_two_times_and_odd_lines_are_kept_as_written() -> None:
    text = (
        "PN10\n"
        "Seizure n 3 (seizure B2):\n"
        "File name: PNO6-2.edf\n"
        "Registration start time:1 6.49.25\n"
        "Seizure start time: 15.43.53 (CLINICAL ONSET); 15.43.59 (ELECTRIC ONSET)\n"
        "Seizure end time: 15.45.04 opure 15.44.43\n"
        "Electrodes involved at start of seizure: F3-C3, P3\n"
    )
    (entry,) = parse_seizure_list_text(text, "PN10").entries
    assert entry == SeizureEntry(
        3,
        2,
        "PNO6-2.edf",
        t("06.49.25"),  # "1 6.49.25" as written; the EDF header's start wins later
        None,
        (t("15.43.53"), t("15.43.59")),
        (t("15.45.04"), t("15.44.43")),
    )


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("Seizure n 1\nFile name: a.edf\nSeizure start time: 10.00.00\n", "has no end time"),
        ("Seizure n 1\nSeizure start time: 1.00.00\nEnd time: 1.00.09\n", "has no file name"),
        ("Seizure start time: 10.00.00\n", "before any 'Seizure n' line"),
        ("Seizure n 1\nFile name: a.edf\nStart time: 24.00.00\n", "not a time of day"),
        ("Seizure n 1\nFile name: a.edf\nStart time: soon\n", "no time in"),
        ("Seizure n 1\nStart time: 1.00.00\nFile name: a.edf\n", "a file name after"),
        ("Seizure n 1\nFile name: a\nStart time: 1.00.00\nStart time: 1.00.01\n", "starts twice"),
        ("PN99\nData Sampling Rate: 512 Hz\n", "no 'Seizure n' entry"),
    ],
)
def test_unusable_lists_are_refused(text: str, message: str) -> None:
    with pytest.raises(SienaError, match=message):
        parse_seizure_list_text(text, "PN99")


# ------------------------------------------------------------- electrodes and files


def test_electrodes_use_the_new_10_20_names() -> None:
    assert [electrode_key(x) for x in ("EEG T3", " eeg fp2 ", "EEG T6", "F8", "T5")] == [
        "T7",
        "FP2",
        "P8",
        "F8",
        "P7",
    ]
    assert montage_pairs(["FP1-F7", "f7-t7", "T7-P7", "P8-O2"]) == [
        ("FP1", "F7"),
        ("F7", "T7"),
        ("T7", "P7"),
        ("P8", "O2"),
    ]
    labels = ["EEG Fp1", "EEG F7", "EEG T3", "EEG T5", "EEG FP2", "EEG Fp2", "SPO2"]
    assert find_electrodes(labels, ["FP1", "T7", "P7", "FP2"]) == {
        "FP1": 0,
        "T7": 2,
        "P7": 3,
        "FP2": 4,  # the first of two labels wins
    }
    with pytest.raises(MissingChannels) as excinfo:
        find_electrodes(labels, ["O1", "FP1", "O2"], "PN99-1.edf")
    assert excinfo.value.missing == ("O1", "O2")
    with pytest.raises(SienaError, match="not a bipolar pair"):
        montage_pairs(["FP1"])


def header(name: str, start: str, hours: float) -> EdfHeader:
    moment = datetime.strptime(f"2016-01-01 {start}", "%Y-%m-%d %H.%M.%S")
    n = round(hours * 3600 * 512)
    return EdfHeader(Path(name), ("EEG Fp1",), (512.0,), (n,), moment, n / 512, (0.125,))


def test_files_follow_their_numbers_at_the_first_matching_time_of_day() -> None:
    heads = {
        h.path.name: h
        for h in (
            header("PN10-10.edf", "08.45.22", 2.0),
            header("PN10-1.edf", "05.40.05", 2.5),
            header("PN10-4.5.6.edf", "12.11.21", 4.0),
            header("PN10-7.8.9.edf", "16.11.21", 1.0),
            header("PN10-11.edf", "07.00.00", 1.0),
        )
    }
    order, starts = place_by_number(heads)
    assert order == ["PN10-1.edf", "PN10-4.5.6.edf", "PN10-7.8.9.edf", "PN10-10.edf", "PN10-11.edf"]
    origin = t("05.40.05")
    assert starts == [
        0.0,
        t("12.11.21") - origin,  # later the same day
        t("16.11.21") - origin,  # right as 4.5.6 ends
        86_400 + t("08.45.22") - origin,  # the next morning
        2 * 86_400 + t("07.00.00") - origin,  # 07:00 has passed when 10 ends: a day on
    ]


def test_a_recording_over_midnight_and_one_too_long() -> None:
    order, starts = place_by_number(
        {
            "PN16-1.edf": header("PN16-1.edf", "22.00.00", 4.0),
            "PN16-2.edf": header("PN16-2.edf", "01.00.00", 1.0),
        }
    )
    assert starts == [0.0, 27 * 3600.0]  # 01:00 after the first file ends at 02:00
    with pytest.raises(SienaError, match="ambiguous"):
        place_by_number({"PN16-1.edf": header("PN16-1.edf", "22.00.00", 24.0)})


def test_seizures_land_in_their_files_with_the_header_start() -> None:
    listing = parse_seizure_list(FIXTURES / "Seizures-list-PN01.txt")
    heads = {"PN01-1.edf": header("PN01-1.edf", "19.00.44", 13.5)}
    seizures, notes = map_seizures(listing, heads, {"PN01-1.edf": 100.0})
    assert [(z.file, z.onset_s, z.offset_s) for z in seizures] == [
        (
            "PN01-1.edf",
            100.0 + t("21.51.02") - t("19.00.44"),
            100.0 + t("21.51.56") - t("19.00.44"),
        ),
        (
            "PN01-1.edf",
            100.0 + 86_400 + t("07.53.17") - t("19.00.44"),
            100.0 + 86_400 + t("07.54.31") - t("19.00.44"),
        ),
    ]
    assert notes == [
        f"seizure {n}: PN01.edf names no file; PN01-1.edf starts at its registration time 19.00.44"
        for n in (1, 2)
    ]


def test_names_are_matched_by_rule_and_the_header_start_wins() -> None:
    text = (
        "Seizure n 1:\nFile name: PNO6-1.edf\nRegistration start time: 04.21.20\n"
        "Seizure start time: 05.54.25\nSeizure end time: 05.55.29\n"
        "Seizure n 2:\nFile name: PN06-2.EDF\n"
        "Seizure start time: 23.39.09 or 23.39.01\nSeizure end time: 23.40.18\n"
    )
    heads = {
        "PN06-1.edf": header("PN06-1.edf", "04.21.22", 2.7),
        "PN06-2.edf": header("PN06-2.edf", "21.11.29", 3.5),
    }
    seizures, notes = map_seizures(
        parse_seizure_list_text(text, "PN06"), heads, {"PN06-1.edf": 0.0, "PN06-2.edf": 60_000.0}
    )
    assert [z.onset_s for z in seizures] == [
        t("05.54.25") - t("04.21.22"),
        60_000.0 + t("23.39.01") - t("21.11.29"),  # the earliest start
    ]
    # 04.21.20 is within 2 s of the header's 04.21.22, so that difference is not noted.
    assert notes == [
        "seizure 1: PNO6-1.edf read as PN06-1.edf (the letter O for a zero)",
        "seizure 2: its start time lists 23.39.09, 23.39.01; the earliest is used",
    ]


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        (
            "File name: PN00-3.edf\nSeizure start time: 18.28.29\nSeizure end time: 19.29.29",
            "ends at 19.29.29, outside PN00-3.edf",
        ),
        (
            "File name: PN00-3.edf\nSeizure start time: 19.28.29\nSeizure end time: 19.29.29",
            "starts at 19.28.29, after PN00-3.edf ends",
        ),
        (
            "File name: PN00-3.edf\nSeizure start time: 18.28.29\nSeizure end time: 18.28.00",
            "before it starts",
        ),
        (
            "File name: PN00-9.edf\nSeizure start time: 18.28.29\nSeizure end time: 18.29.00",
            "matches none of",
        ),
    ],
)
def test_seizures_that_do_not_fit_their_file_drop_the_patient(entry: str, message: str) -> None:
    heads = {"PN00-3.edf": header("PN00-3.edf", "18.15.44", 2509 / 3600)}
    listing = parse_seizure_list_text(f"Seizure n 3\n{entry}\n", "PN00")
    with pytest.raises(SienaError, match=message):
        map_seizures(listing, heads, {"PN00-3.edf": 0.0})


# --------------------------------------------------------------------------- samples


def test_bipolar_channels_are_resampled_and_scaled_to_chbmit_units(
    write_edf, tmp_path: Path
) -> None:
    fs, n = 512, 512 * 10
    time = np.arange(n) / fs
    wave = np.round(4000 * np.sin(2 * np.pi * 5 * time)).astype(np.int64)
    labels = ["EEG Fp1", "EEG F7", "EEG T3", "SPO2"]
    digital = np.stack([wave, -wave, np.full(n, 2000), np.full(n, 97)])
    path = write_edf(
        tmp_path / "PN99-1.edf",
        labels,
        digital,
        datetime(2016, 1, 1, 10),
        fs=fs,
        scales=[SIENA_SCALE] * 4,
    )
    head = read_header(path)
    pairs = montage_pairs(["FP1-F7", "F7-T7"])
    indices = find_electrodes(head.labels, ["FP1", "F7", "T7"])
    out, info = read_bipolar(path, head, pairs, indices, 0.25)
    assert out.dtype == np.int16 and out.shape == (2, n // 2)
    uv = digital[:3].astype(np.float64) * 0.125
    for row, (a, b) in enumerate([(0, 1), (1, 2)]):
        expected = np.floor(resample_poly(uv[a] - uv[b], 1, 2) / 0.25 + 0.5)
        np.testing.assert_array_equal(out[row], np.clip(expected, -32768, 32767))
    # FP1-F7 is 1000 µV at 5 Hz: 4000 counts of 0.25 µV, kept through the resampling.
    middle = out[:, 256:-256].astype(np.float64)
    assert np.max(np.abs(middle[0])) == pytest.approx(4000, rel=0.01)
    assert np.mean(middle[1]) == pytest.approx(-1000, abs=5)  # T3 sits at +250 µV
    assert info["scale_factor"] == {"FP1": 0.5, "F7": 0.5, "T7": 0.5}
    assert info["saturated"] == {"FP1-F7": 0, "F7-T7": 0}
    _, tight = read_bipolar(path, head, pairs, indices, 0.01)
    assert tight["saturated"]["FP1-F7"] > 0


# ----------------------------------------------------------------- a whole patient

LABELS = {
    "sph_min": 1,
    "sop_min": 2,
    "leading_gap_min": 3,
    "interictal_margin_h": 0.0625,
    "min_interictal_h": 0.1,
    "max_seizures_per_day": 1000,
}
ELECTRODES = ["EEG Fp1", "EEG F7", "EEG T3", "EEG Fp2", "EEG F8", "EEG T4", "HR"]


def siena_patient(
    write_edf,
    root: Path,
    patient: str,
    files: list[tuple[str, int]],
    seizures: list[tuple[int, str, str]],
    *,
    labels=ELECTRODES,
    seed: int = 0,
) -> None:  # noqa: ANN001
    """EDF files (name, start of day in seconds, 20 minutes each) and a seizure list."""
    rng = np.random.default_rng(seed)
    for name, start in files:
        n = 20 * 60 * 512
        data = rng.normal(scale=85, size=(len(labels), n)).round()
        moment = datetime(2016, 1, 1).replace(
            hour=start // 3600, minute=start % 3600 // 60, second=start % 60
        )
        write_edf(
            root / patient / name, labels, data, moment, fs=512, scales=[SIENA_SCALE] * len(labels)
        )
    lines = [patient, "", "Data Sampling Rate: 512 Hz", ""]
    for number, (index, onset, offset) in enumerate(seizures, start=1):
        lines += [
            f"Seizure n {number}",
            f"File name: {files[index][0]}",
            f"Seizure start time: {onset}",
            f"Seizure end time: {offset}",
            "",
        ]
    (root / patient / f"Seizures-list-{patient}.txt").write_text("\r\n".join(lines))


@pytest.fixture
def siena_cfg(repo_root: Path, tmp_path: Path):  # noqa: ANN201
    config = tmp_path / "experiment.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "extends": str(repo_root / "configs" / "default.yaml"),
                "paths": {
                    "raw_siena": str(tmp_path / "raw"),
                    "interim": str(tmp_path / "interim"),
                    "processed": str(tmp_path / "processed"),
                    "results": str(tmp_path / "results"),
                },
                "labels": LABELS,
                "splits": {"boundary_buffer_min": 1},
            }
        )
    )
    return load_config(config)


def test_a_patient_becomes_a_phase_1_case(write_edf, siena_cfg, tmp_path: Path) -> None:  # noqa: ANN001
    raw = tmp_path / "raw"
    siena_patient(
        write_edf,
        raw,
        "PN90",
        [("PN90-2.edf", t("10.30.00")), ("PN90-1.edf", t("10.00.00"))],
        [(1, "10.12.00", "10.12.30"), (0, "10.45.00", "10.45.20")],
    )
    case = build_siena_case("PN90", raw, siena_cfg, siena_cfg, 0.25)
    assert (case.n_files, case.n_seizures, case.n_leading, case.n_scorable) == (2, 2, 2, 2)
    assert case.included and case.reasons == ()
    assert case.recorded_h == pytest.approx(40 / 60)
    assert case.scale["factors"] == [0.5] and case.scale["target_uv_per_count"] == 0.25
    timeline = Timeline.load(tmp_path / "interim" / "PN90" / "timeline.json")
    assert [s.file for s in timeline.segments] == ["PN90-1.edf", "PN90-2.edf"]
    assert [s.start_s for s in timeline.segments] == [0.0, 1800.0]
    assert [(z.onset_s, z.offset_s) for z in timeline.seizures] == [
        (720.0, 750.0),
        (2700.0, 2720.0),
    ]
    assert timeline.gaps == ((1200.0, 1800.0),) and timeline.uv_per_count == 0.25
    cache = np.load(tmp_path / "interim" / "PN90" / "raw" / "PN90-1.npy")
    assert cache.dtype == np.int16 and cache.shape == (4, 20 * 60 * 256)
    train, stream = load_windows(tmp_path / "processed" / "PN90" / "windows.npz")
    assert train.size and stream.size and set(np.unique(stream["block_id"])) >= {0, 1}
    folds = json.loads((tmp_path / "processed" / "PN90" / "folds.json").read_text())
    assert folds["folds"] == [] and len(folds["blocks"]) == 2 and folds["dataset"] == "siena"
    # A second build reuses the caches.
    before = (tmp_path / "interim" / "PN90" / "raw" / "PN90-1.npy").stat().st_mtime_ns
    again = build_siena_case("PN90", raw, siena_cfg, siena_cfg, 0.25)
    assert (tmp_path / "interim" / "PN90" / "raw" / "PN90-1.npy").stat().st_mtime_ns == before
    assert again.scale["files"][0] == {"file": "PN90-1.edf", "cached": True}


def test_one_scorable_leading_seizure_is_enough_and_a_missing_electrode_drops(
    write_edf, siena_cfg, tmp_path: Path
) -> None:  # noqa: ANN001
    raw = tmp_path / "raw"
    siena_patient(
        write_edf, raw, "PN91", [("PN91-1.edf", t("08.00.00"))], [(0, "08.15.00", "08.15.30")]
    )
    case = build_siena_case("PN91", raw, siena_cfg, siena_cfg, 0.25)
    assert (case.n_scorable, case.included) == (1, True)  # D91: one is enough on Siena
    siena_patient(
        write_edf,
        raw,
        "PN92",
        [("PN92-1.edf", t("08.00.00"))],
        [(0, "08.15.00", "08.15.30")],
        labels=ELECTRODES[:5],
    )
    with pytest.raises(MissingChannels, match="T8"):
        build_siena_case("PN92", raw, siena_cfg, siena_cfg, 0.25)
