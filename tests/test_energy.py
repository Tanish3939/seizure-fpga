"""Task 10.3: energy per inference, Vivado's estimate and the board's measurement apart."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from seizure.config import load_config
from seizure.energy import EnergyError, check_manual, compute_energy, write_energy


@pytest.fixture
def cfg(default_config_path: Path, tmp_path: Path):  # noqa: ANN201
    return load_config(default_config_path, [f"paths.results={tmp_path}"])


def put(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))


MANUAL = {
    "meter": {"model": "Example UM-1", "resolution_w": 0.001},
    "repeat_s": 60,
    "watts": {"idle": [2.0, 2.0, 2.0], "fpga": [2.1, 2.2, 2.3], "c": [2.5, 2.5, 2.5]},
}
BENCH = {
    "sources": [
        {"n_channels": 4, "profile": "timing-only"},
        {"n_channels": 8, "profile": "trained"},
    ],
    "rows": [
        {"metric": "ip_total", "n_channels": 4, "statistic": "median", "value": 250.0},
        {"metric": "ip_total", "n_channels": 8, "statistic": "median", "value": 310.0},
    ],
}
IMPL = {
    "power": {
        "pl_dynamic_w": 0.1,
        "values": {"Total On-Chip Power (W)": 1.7, "Confidence Level": "Low"},
    }
}
SOAK = {
    "runs": [
        {"target": "idle", "windows_per_s": 0.0},
        {"target": "fpga", "windows_per_s": 1000.0},
        {"target": "fpga", "windows_per_s": 3000.0},
        {"target": "c", "windows_per_s": 500.0},
    ]
}


def test_nothing_measured_yet_says_why(cfg) -> None:  # noqa: ANN001
    record = compute_energy(cfg)
    assert record["vivado_estimate"] is None and record["board_measurement"] is None
    assert [m.split(":")[0] for m in record["missing"]] == [
        "no hw/impl.json",
        "no board/power_manual.json",
    ]


def test_both_sources_stay_apart_and_labelled(cfg, tmp_path: Path) -> None:  # noqa: ANN001
    put(tmp_path / "hw" / "impl.json", IMPL)
    put(tmp_path / "board" / "board_bench.json", BENCH)
    put(tmp_path / "board" / "power_manual.json", MANUAL)
    put(tmp_path / "board" / "soak.json", SOAK)
    record = write_energy(cfg)
    assert json.loads((tmp_path / "energy.json").read_text()) == json.loads(json.dumps(record))
    vivado = record["vivado_estimate"]
    assert vivado["label"].startswith("Vivado estimate") and "vectorless" in vivado["label"]
    # 0.1 W over the largest trained profile's 310 µs: 31 µJ.
    assert (vivado["n_channels"], vivado["ip_time_us"]) == (8, 310.0)
    assert vivado["energy_per_inference_uj"] == pytest.approx(31.0)
    board = record["board_measurement"]
    assert board["label"].startswith("Board measurement: the whole PYNQ-Z2")
    assert board["meter"]["model"] == "Example UM-1" and board["idle_w"]["mean"] == 2.0
    fpga = board["targets"]["fpga"]
    # median rate 2000 windows/s: 500 µs a window; 0.2 W more than idle: 100 µJ.
    assert fpga["time_per_window_us"] == pytest.approx(500.0)
    assert fpga["delta_w"] == pytest.approx(0.2)
    assert fpga["energy_per_inference_uj"] == pytest.approx(100.0)
    assert fpga["energy_range_uj"] == pytest.approx([50.0, 150.0])
    c = board["targets"]["c"]
    assert c["energy_per_inference_uj"] == pytest.approx(0.5 * 2000.0)
    assert set(board["targets"]) == {"fpga", "c"} and record["missing"] == []
    assert record["config_sha256"] and record["seed"] == cfg.seed


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"meter": {"model": "<make and model>", "resolution_w": 0.001}}, "meter.model"),
        ({"meter": {"model": "UM", "resolution_w": 0}}, "resolution_w"),
        ({"repeat_s": 30}, "repeat_s must be at least 60"),
        ({"watts": {**MANUAL["watts"], "c": [2.5, 2.5]}}, "watts.c needs at least 3"),
        ({"watts": {**MANUAL["watts"], "idle": [2.0, -1.0, 2.0]}}, "watts.idle"),
        ({"watts": {**MANUAL["watts"], "gpu": [1.0, 1.0, 1.0]}}, "unknown targets"),
    ],
)
def test_the_manual_file_is_checked(change: dict[str, Any], message: str) -> None:
    with pytest.raises(EnergyError, match=message):
        check_manual({**MANUAL, **change})


def test_readings_need_a_soak_run_for_their_rate(cfg, tmp_path: Path) -> None:  # noqa: ANN001
    put(
        tmp_path / "board" / "power_manual.json",
        {**MANUAL, "watts": {**MANUAL["watts"], "numpy": [2.4] * 3}},
    )
    put(tmp_path / "board" / "soak.json", SOAK)
    with pytest.raises(EnergyError, match="no numpy run"):
        compute_energy(cfg)
