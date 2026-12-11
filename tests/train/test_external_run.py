"""The external test end to end on synthetic Siena patients (SPEC.md, Task 10.4).

The CHB-MIT side is the synthetic dataset after ``filter-golden``; the base model trains
on its three cases. PN90 has two scorable leading seizures (base, calibA, ftB1; test on
block 1), PN91 one (base and calibA, tested from the buffer after its calibration hour),
and PN92 lacks an electrode, so it is dropped. R7's guard is tested in
``tests/test_external.py``; here the run is called directly.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from pyedflib import highlevel

from seizure.config import Config, config_hash, load_config
from seizure.external import (
    ExternalError,
    results_path,
    run_external_test,
    siena_config,
    siena_profile_id,
)
from seizure.golden.blob import unpack

pytestmark = pytest.mark.xdist_group("phase10_external")

PERSONALIZE = (
    "personalize.calib_minutes=4",
    "personalize.adabn_minutes=2",
    "personalize.ft_epochs=2",
    "personalize.ft_qat_epochs=1",
    "personalize.base_epoch_windows=1500",
)
ELECTRODES = ["EEG Fp1", "EEG F7", "EEG T3", "EEG Fp2", "EEG F8", "EEG T4", "HR"]
#: Signs that put the preictal rhythm into every bipolar pair (FP1-F7, F7-T7, ...).
SIGNS = [1, -1, 1, 1, -1, 1, 0]
SCALE = (-4096.0, 4095.875, -32768, 32767)  # Siena's: 0.125 µV per count


def hms(seconds: int) -> str:
    return f"{seconds // 3600:02d}.{seconds % 3600 // 60:02d}.{seconds % 60:02d}"


def write_patient(
    root: Path,
    patient: str,
    files: list[tuple[int, int]],
    seizures: list[tuple[int, int, int]],
    rng: np.random.Generator,
    labels: list[str] = ELECTRODES,
) -> None:
    """Files (start of day, minutes) and seizures (file index, start of day, seconds);
    noise of 15 µV per bipolar pair and a 100 µV, 20 Hz rhythm in the 2 minutes before
    the last minute before each seizure (the test config's SOP and SPH)."""
    folder = root / patient
    folder.mkdir(parents=True)
    lines = [patient, "", "Data Sampling Rate: 512 Hz", ""]
    for number, (index, onset, length) in enumerate(seizures, start=1):
        lines += [
            f"Seizure n {number}",
            f"File name: {patient}-{index + 1}.edf",
            f"Seizure start time: {hms(onset)}",
            f"Seizure end time: {hms(onset + length)}",
            "",
        ]
    (folder / f"Seizures-list-{patient}.txt").write_text("\r\n".join(lines))
    for index, (start, minutes) in enumerate(files):
        n = minutes * 60 * 512
        clock = start + np.arange(n) / 512
        uv = rng.normal(scale=15 / np.sqrt(2), size=(len(labels), n))
        for file_index, onset, _ in seizures:
            if file_index == index:
                inside = (clock >= onset - 180) & (clock < onset - 60)
                rhythm = 50.0 * np.sin(2 * np.pi * 20.0 * clock[inside])
                uv[:, inside] += np.array(SIGNS[: len(labels)])[:, None] * rhythm
        digital = np.clip(np.round(uv / 0.125), -32768, 32767).astype(np.int32)
        headers = [
            highlevel.make_signal_header(
                label,
                dimension="uV",
                sample_frequency=512,
                physical_min=SCALE[0],
                physical_max=SCALE[1],
                digital_min=SCALE[2],
                digital_max=SCALE[3],
            )
            for label in labels
        ]
        moment = datetime(2016, 1, 1, start // 3600, start % 3600 // 60, start % 60)
        highlevel.write_edf(
            str(folder / f"{patient}-{index + 1}.edf"),
            list(digital),
            headers,
            highlevel.make_header(startdate=moment),
            digital=True,
        )


@pytest.fixture(scope="module")
def e_cfg(filtered, fast_overrides: tuple[str, ...], tmp_path_factory) -> Config:  # noqa: ANN001
    raw = tmp_path_factory.mktemp("siena_raw")
    rng = np.random.default_rng(90)
    ten, eight = 10 * 3600, 8 * 3600
    write_patient(
        raw, "PN90", [(ten, 20), (ten + 1800, 20)], [(0, ten + 720, 30), (1, ten + 2700, 20)], rng
    )
    write_patient(raw, "PN91", [(eight, 30)], [(0, eight + 1200, 30)], rng)
    write_patient(raw, "PN92", [(eight, 20)], [(0, eight + 900, 30)], rng, ELECTRODES[:5])
    return load_config(filtered.config, [*fast_overrides, *PERSONALIZE, f"paths.raw_siena={raw}"])


@pytest.fixture(scope="module")
def ran(e_cfg: Config) -> dict:
    return run_external_test(e_cfg, frozen_commit="f" * 40)


def test_patients_are_built_dropped_and_included(ran: dict, e_cfg: Config) -> None:
    assert [p["patient"] for p in ran["patients"]] == ["PN90", "PN91"]
    assert [d["patient"] for d in ran["dropped"]] == ["PN92"]
    assert "T8" in ran["dropped"][0]["reason"]
    assert ran["included"] == ["PN90", "PN91"] and ran["not_evaluated"] == []
    assert ran["chbmit_scale"]["uv_per_count"] == 0.25
    assert ran["config_sha256"] == config_hash(e_cfg) and ran["frozen"]["commit"] == "f" * 40
    assert ran["protocol"]["min_scorable_leading_seizures"] == 1
    # Siena's own mains frequency, Task 3.1's 50 Hz set; everything else is CHB-MIT's.
    assert (ran["protocol"]["notch_hz"], ran["protocol"]["chbmit_notch_hz"]) == (50.0, 60)
    assert ran["siena_config_sha256"] == config_hash(siena_config(e_cfg))
    assert ran["base_model"]["train_cases"] == ["chb90", "chb91", "chb92"]
    saved = json.loads(results_path(e_cfg).read_text())
    assert saved["included"] == ran["included"] and saved["note"].startswith(
        "Research demonstrator"
    )


def test_stages_and_test_windows_follow_the_seizure_count(ran: dict) -> None:
    pn90, pn91 = ran["results"]["PN90"], ran["results"]["PN91"]
    assert pn90["stages"] == ["base", "calibA", "ftB1"] and pn90["test"]["first_block"] == 1
    assert pn91["stages"] == ["base", "calibA"] and pn91["test"]["first_block"] == 0
    # PN91's test starts a minute (the boundary buffer) after its 4-minute calibration.
    assert 4 * 60 + 60 <= pn91["test"]["from_s"] < 7 * 60
    for patient in ("PN90", "PN91"):
        for stage, result in ran["results"][patient]["results"].items():
            assert result["n_seizures"] == 1 and result["test_h"] > 0, (patient, stage)
    summary = ran["summary"]
    assert [summary[s]["n_patients"] for s in ("base", "calibA", "ftB1")] == [2, 2, 1]
    assert all(0 <= summary[s]["n_significant"] <= summary[s]["n_patients"] for s in summary)


def test_every_stage_saves_a_valid_profile(ran: dict, e_cfg: Config) -> None:
    root = results_path(e_cfg).parent
    for patient, found in ran["results"].items():
        for stage in found["stages"]:
            profile = unpack((root / patient / stage / "profile.bin").read_bytes())
            assert profile.profile_id == siena_profile_id(patient, stage)
            metrics = json.loads((root / patient / stage / "metrics.json").read_text())
            assert (
                metrics["config_sha256"] == ran["siena_config_sha256"] and metrics["stage"] == stage
            )
    base = Path(e_cfg.paths.results) / "external" / "base_model"
    assert {p.name for p in base.iterdir()} >= {"model.pt", "profile.bin", "metrics.json"}


def test_it_runs_once(ran: dict, e_cfg: Config) -> None:
    with pytest.raises(ExternalError, match="already run"):
        run_external_test(e_cfg)
