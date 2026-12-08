"""End to end: ``seizure download`` and ``seizure build-data`` on a tiny synthetic release
served over local HTTP (SPEC.md, Tasks 1.1-1.8).

Four cases of 8-minute EDF files: chb01, chb03 and chb21 meet the inclusion rules with
label horizons shrunk to fit, chb02 has one seizure and is excluded. chb01 has a file
without F8-T8, and chb21 runs past midnight (summary hours 24 and 25).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import yaml

import seizure.data.download as download_mod
from seizure.cli import EXIT_FAILED, main
from seizure.config import config_hash, load_config
from seizure.data.splits import check_fold, load_folds
from seizure.data.timeline import Timeline
from seizure.data.windows import load_windows

CHANNELS = ("FP1-F7", "F7-T7", "FP2-F8", "F8-T8")
NO_F8_T8 = ("FP1-F7", "F7-T7", "FP2-F8", "T8-P8")
FS = 256
FILE_S = 480  # every file lasts 8 minutes
ONSET_S, OFFSET_S = 300, 320  # the seizure of a seizure file, in seconds from its start
DAY0 = datetime(2076, 11, 6)

#: Horizons shrunk to fit 8-minute files; the rest is the default config. The margin is
#: 225 s, exact in binary, and longer than SPH + SOP (180 s).
LABELS = {
    "sph_min": 1,
    "sop_min": 2,
    "leading_gap_min": 3,
    "interictal_margin_h": 0.0625,
    "min_interictal_h": 0.1,
    "max_seizures_per_day": 1000,
}


@dataclass(frozen=True)
class File:
    name: str
    start_min: int  # minutes after midnight of DAY0; may pass into the next day
    seizure: bool = False
    labels: tuple[str, ...] = CHANNELS


PLAN = {
    "chb01": [
        File("chb01_01.edf", 10 * 60),
        File("chb01_02.edf", 11 * 60, seizure=True),
        File("chb01_03.edf", 12 * 60, seizure=True),
        File("chb01_04.edf", 13 * 60, seizure=True),
        File("chb01_05.edf", 14 * 60, labels=NO_F8_T8),
    ],
    "chb02": [
        File("chb02_01.edf", 9 * 60),
        File("chb02_02.edf", 10 * 60, seizure=True),
    ],
    "chb03": [
        File("chb03_01.edf", 8 * 60),
        File("chb03_02.edf", 9 * 60, seizure=True),
        File("chb03_03.edf", 10 * 60, seizure=True),
        File("chb03_04.edf", 11 * 60, seizure=True),
    ],
    "chb21": [
        File("chb21_01.edf", 22 * 60, seizure=True),
        File("chb21_02.edf", 23 * 60, seizure=True),
        File("chb21_03.edf", 24 * 60 + 10, seizure=True),
        File("chb21_04.edf", 25 * 60),
    ],
}
INCLUDED = ["chb01", "chb03", "chb21"]


def _hms(minutes: int) -> str:
    return f"{minutes // 60}:{minutes % 60:02d}:00"


def _summary(files: list[File]) -> str:
    lines = ["Data Sampling Rate: 256 Hz", "*" * 25, "", "Channels in EDF Files:", "*" * 22]
    lines += [f"Channel {i}: {name}" for i, name in enumerate(CHANNELS, 1)]
    current = CHANNELS
    for f in files:
        if f.labels != current:
            lines += ["", "Channels changed:", "*" * 17]
            lines += [f"Channel {i}: {name}" for i, name in enumerate(f.labels, 1)]
            current = f.labels
        lines += [
            "",
            f"File Name: {f.name}",
            f"File Start Time: {_hms(f.start_min)}",
            f"File End Time: {_hms(f.start_min + FILE_S // 60)}",
            f"Number of Seizures in File: {int(f.seizure)}",
        ]
        if f.seizure:
            lines += [
                f"Seizure Start Time: {ONSET_S} seconds",
                f"Seizure End Time: {OFFSET_S} seconds",
            ]
    return "\n".join(lines) + "\n"


@pytest.fixture
def release(http_mirror, write_edf, rng, tmp_path: Path, repo_root: Path, monkeypatch):
    """The synthetic release on the local server, and an experiment config that uses it."""
    root = http_mirror.root
    data, records, with_seizures = {}, [], []
    for case, files in PLAN.items():
        for f in files:
            values = rng.integers(-2048, 2048, size=(len(f.labels), FILE_S * FS))
            start = DAY0 + timedelta(minutes=f.start_min)
            write_edf(root / case / f.name, f.labels, values, start)
            data[f"{case}/{f.name}"] = values
            records.append(f"{case}/{f.name}")
            if f.seizure:
                with_seizures.append(f"{case}/{f.name}")
                (root / case / f"{f.name}.seizures").write_bytes(b"synthetic annotation")
        (root / case / f"{case}-summary.txt").write_text(_summary(files), encoding="utf-8")
    (root / "RECORDS").write_text("\n".join(records) + "\n", encoding="utf-8")
    (root / "RECORDS-WITH-SEIZURES").write_text("\n".join(with_seizures) + "\n", encoding="utf-8")
    http_mirror.write_sums()
    monkeypatch.setattr(download_mod, "CHBMIT_URL", http_mirror.url)

    work = tmp_path / "work"
    config = tmp_path / "experiment.yaml"
    experiment = {
        "extends": str(repo_root / "configs" / "default.yaml"),
        "paths": {
            "raw_chbmit": str(work / "raw" / "chbmit"),
            "raw_siena": str(work / "raw" / "siena"),
            "interim": str(work / "interim"),
            "processed": str(work / "processed"),
        },
        "labels": LABELS,
        "splits": {"boundary_buffer_min": 1},
    }
    config.write_text(yaml.safe_dump(experiment), encoding="utf-8")
    return http_mirror, config, data


def _run(*args: str) -> int:
    return main(list(args))


def test_download_then_build_data(release, tmp_path: Path, capsys) -> None:
    server, config, data = release
    cfg = load_config(config)
    raw, interim, processed = (
        Path(cfg.paths.raw_chbmit),
        Path(cfg.paths.interim),
        Path(cfg.paths.processed),
    )
    report = tmp_path / "reports" / "phase1_data.md"

    assert _run("download", "--config", str(config), "--jobs", "3") == 0
    assert "files verified against SHA256SUMS.txt" in capsys.readouterr().out
    build = ("build-data", "--config", str(config), "--report", str(report))
    assert _run(*build, "--jobs", "2") == 0
    out = capsys.readouterr().out
    assert "4 cases built; 3 included (chb01, chb03, chb21); leakage check passed on 12" in out

    # cases.json: one row per case, with provenance (R12).
    cases = json.loads((processed / "cases.json").read_text(encoding="utf-8"))
    assert cases["included"] == INCLUDED
    assert cases["config_sha256"] == config_hash(cfg) and cases["seed"] == cfg.seed
    sums_digest = hashlib.sha256((server.root / "SHA256SUMS.txt").read_bytes()).hexdigest()
    assert cases["sha256sums_sha256"] == sums_digest
    rows = {row["case"]: row for row in cases["cases"]}
    margin_s = LABELS["interictal_margin_h"] * 3600
    hop_s = cfg.data.eval_hop_s
    before_seizure = (ONSET_S - margin_s) // hop_s * hop_s  # interictal seconds per seizure file
    chb01 = rows["chb01"]
    assert chb01["n_files"] == 5 and chb01["dropped_files"] == ["chb01_05.edf"]
    assert (chb01["n_seizures"], chb01["n_leading"], chb01["n_scorable"]) == (3, 3, 3)
    assert chb01["interictal_h"] == pytest.approx((FILE_S + 3 * before_seizure) / 3600)
    assert chb01["preictal_h"] == pytest.approx(3 * LABELS["sop_min"] / 60)
    assert chb01["recorded_h"] == pytest.approx(5 * FILE_S / 3600)
    assert chb01["n_blocks"] == 3 and chb01["n_folds"] == 4
    assert chb01["leakage_check"] == "passed (4 folds)"
    for case in INCLUDED:  # every block holds interictal and preictal windows here
        assert rows[case]["loso_train_missing"] == {"preictal": 0, "interictal": 0}
        assert rows[case]["loso_val_missing"] == {"preictal": 0, "interictal": 0}
    chb02 = rows["chb02"]
    assert not chb02["included"]
    assert chb02["reasons"] == ["1 scorable leading seizure(s), fewer than 3"]
    assert chb02["n_folds"] == 0 and chb02["leakage_check"].startswith("not applicable")

    # The timeline: files placed by header time across midnight, the dropped file kept.
    tl01 = Timeline.load(interim / "chb01" / "timeline.json")
    assert [s.usable for s in tl01.segments] == [True] * 4 + [False]
    assert tl01.segments[-1].missing_channels == ("F8-T8",)
    assert [z.onset_s for z in tl01.seizures] == [3600 * h + ONSET_S for h in (1, 2, 3)]
    tl21 = Timeline.load(interim / "chb21" / "timeline.json")
    assert [s.start_s for s in tl21.segments] == [0.0, 3600.0, 7800.0, 10800.0]
    assert not any("differs from the EDF header" in note for note in tl21.notes)

    # Raw caches: int16, the configured channels, exactly the EDF's digital values (N2).
    for index, segment in enumerate(tl01.segments):
        path = tl01.cache_path(interim / "chb01" / "raw", index)
        if not segment.usable:
            assert not path.exists()
            continue
        cached = np.load(path)
        assert cached.dtype == np.int16
        np.testing.assert_array_equal(cached, data[f"chb01/{segment.file}"])

    # Window tables and folds, re-checked from the files on disk.
    train, stream = load_windows(processed / "chb01" / "windows.npz")
    assert 4 not in stream["seg_idx"]  # nothing from the file without F8-T8
    assert stream.size == 4 * FILE_S / hop_s
    assert set(np.unique(train["label"])) == {0, 1}
    blocks, folds, meta = load_folds(processed / "chb01" / "folds.json")
    assert len(blocks) == 3
    assert [f.name for f in folds] == ["loso_00", "loso_01", "loso_02", "chronological"]
    assert meta["included"] and meta["validation"] == "per_class_tail"
    assert meta["val_tail_fraction"] == cfg.splits.val_tail_fraction
    assert meta["boundary_buffer_min"] == 1 and meta["leakage_check"] == "passed (4 folds)"
    assert meta["config_sha256"] == config_hash(cfg)
    assert set(meta["class_counts"]) == {f.name for f in folds}
    assert all(c["train_preictal"] > 0 for c in meta["class_counts"].values())
    starts = [s.start_s for s in tl01.segments]
    for fold in folds:
        check_fold(fold, train, stream, blocks, starts, FS, cfg.data.window_samples)
    _, folds02, meta02 = load_folds(processed / "chb02" / "folds.json")
    assert folds02 == [] and not meta02["included"]

    # Cross-patient folds keep chb01 and chb21 together (R6).
    xp = json.loads((processed / "cross_patient_folds.json").read_text(encoding="utf-8"))
    assert [(f["name"], f["test_cases"], f["train_cases"]) for f in xp["folds"]] == [
        ("xp_chb01+chb21", ["chb01", "chb21"], ["chb03"]),
        ("xp_chb03", ["chb03"], ["chb01", "chb21"]),
    ]

    # The report (Task 1.8).
    text = report.read_text(encoding="utf-8")
    assert "Research demonstrator, not a medical device" in text
    assert "**3 of 4 cases included.**" in text
    assert "passed on all 12 folds" in text
    assert (
        "Of the 9 LOSO folds of the included cases, 0 train without interictal windows and 0 "
        "without preictal windows; 0 validate without interictal windows and 0 without "
        "preictal windows. See `docs/decisions.md` (D26)." in text
    )
    assert "| chb02 | 2 | 0.3 | 0 | 1 | 1 | 1 |" in text
    assert "1 scorable leading seizure(s), fewer than 3" in text
    assert "chb01_05.edf (F8-T8)" in text
    assert "The summaries and RECORDS-WITH-SEIZURES agree" in text
    assert "The summaries and .seizures files agree" in text
    assert f"(SHA-256 `{sums_digest}`)" in text

    # Re-runs: the download is a no-op and the raw caches are reused.
    requests = len(server.requests)
    assert _run("download", "--config", str(config)) == 0
    assert len(server.requests) == requests
    caches = {p: p.stat().st_mtime_ns for p in interim.rglob("*.npy")}
    assert len(caches) == 4 + 2 + 4 + 4
    assert _run(*build, "--jobs", "1") == 0
    assert {p: p.stat().st_mtime_ns for p in interim.rglob("*.npy")} == caches

    # A changed raw file is refused until the download has verified it again.
    victim = raw / "chb03" / "chb03_02.edf"
    blob = bytearray(victim.read_bytes())
    blob[-1] ^= 0xFF
    victim.write_bytes(bytes(blob))
    capsys.readouterr()
    assert _run(*build, "--jobs", "1") == EXIT_FAILED
    assert "chb03/chb03_02.edf" in capsys.readouterr().err
    assert _run("download", "--config", str(config)) == 0
    assert "(1 downloaded" in capsys.readouterr().out
    assert _run(*build, "--jobs", "1") == 0


def test_partial_download_and_build(release, tmp_path: Path, capsys) -> None:
    _, config, _ = release
    cfg = load_config(config)
    report = tmp_path / "partial.md"
    # data.cases picks the cases when --cases is not given.
    assert _run("download", "--config", str(config), "--set", "data.cases=[chb02]") == 0
    raw = Path(cfg.paths.raw_chbmit)
    assert sorted(p.name for p in raw.iterdir() if not p.name.startswith(".")) == [
        "RECORDS",
        "RECORDS-WITH-SEIZURES",
        "SHA256SUMS.txt",
        "chb02",
    ]
    build = ("build-data", "--config", str(config), "--jobs", "1", "--report", str(report))
    assert _run(*build, "--cases", "chb02") == 0
    assert "1 cases built; 0 included (none)" in capsys.readouterr().out
    assert "no included cases, so no folds" in report.read_text(encoding="utf-8")
    assert _run(*build, "--cases", "chb01") == EXIT_FAILED
    assert "not verified" in capsys.readouterr().err
    assert _run(*build, "--cases", "chb99") == EXIT_FAILED
    assert "unknown case(s) ['chb99']" in capsys.readouterr().err


def test_build_data_needs_a_download_first(tmp_path: Path, repo_root: Path, capsys) -> None:
    config = tmp_path / "empty.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "extends": str(repo_root / "configs" / "default.yaml"),
                "paths": {"raw_chbmit": str(tmp_path / "nothing")},
            }
        ),
        encoding="utf-8",
    )
    report = tmp_path / "never.md"
    assert _run("build-data", "--config", str(config), "--report", str(report)) == EXIT_FAILED
    assert "SHA256SUMS.txt is missing" in capsys.readouterr().err
    assert not report.exists()
