"""The testbench log reader behind the final report's bit-exactness chain (Task 10.5)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "hw" / "scripts" / "record_sim.py"

#: Lines as ``tb_seizure_accel.cpp`` prints them (from a ``make hls-host`` run).
BLOCK = """\
sample   before load   errors 7 and 8 as expected
sample   error tests   errors 1-6, 5 and 9 as expected; profile kept
sample   INFER            4 windows  exact
sample   DEBUG_TAP        4 windows  exact
sample   DEBUG_LAYERS     4 windows  exact
sample   FILTER_ONLY      4 windows  exact
sample   mixed modes      4 windows  exact
sample   swap             4 windows each way  exact
chb07    swap          sample -> chb07  exact
chb07    INFER          100 windows  exact
chb07    DEBUG_TAP      100 windows  {verdict}
chb07    DEBUG_LAYERS   100 windows  exact
chb07    FILTER_ONLY    100 windows  exact
chb07    mixed modes    100 windows  exact
chb07    swap             8 windows each way  exact
cycles_compute 0, cycles_total 0 (the timestamp is constant in simulation)
{checks} checks, {mismatches} mismatches: {result}
"""


@pytest.fixture(scope="module")
def rec():
    spec = importlib.util.spec_from_file_location("hw_record_sim", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


def log(verdict: str = "exact", mismatches: int = 0) -> str:
    result = "PASS" if mismatches == 0 else "FAIL"
    return BLOCK.format(verdict=verdict, checks=91234, mismatches=mismatches, result=result)


def test_a_clean_run_is_read_set_by_set(rec) -> None:  # noqa: ANN001
    found = rec.parse_log("INFO: [SIM 1] CSIM start\n" + log())
    assert [(s["set"], s["windows"], s["exact"]) for s in found["sets"]] == [
        ("sample", 4, True),
        ("chb07", 100, True),
    ]
    assert found["sets"][0]["passes"] == dict.fromkeys(rec.MODES, "exact")
    assert found["sets"][1]["swap_each_way"] == {"windows": 8, "result": "exact"}
    assert found["set_swaps"] == [{"from": "sample", "to": "chb07", "result": "exact"}]
    assert (found["windows"], found["checks"], found["mismatches"]) == (104, 91234, 0)
    assert found["cycles"] == {"cycles_compute": 0, "cycles_total": 0}


def test_only_the_last_block_counts(rec) -> None:  # noqa: ANN001
    found = rec.parse_log(
        log("MISMATCH", 3) + "INFO: [COSIM 212-316] Starting C post checking\n" + log()
    )
    assert (found["mismatches"], found["verdict"]) == (0, "PASS")
    assert all(s["exact"] for s in found["sets"])


@pytest.mark.parametrize(
    ("text", "exit_status", "passed"),
    [
        (log(), 0, True),
        (log(), None, True),
        (log(), 1, False),
        (log("MISMATCH", 3), 1, False),
        (log("MISMATCH"), 0, False),  # a pass that printed MISMATCH, even with no count
        ("ERROR: [SIM 211-100] CSim failed with errors.\n", 1, False),
    ],
)
def test_a_run_passes_only_if_everything_was_exact(
    rec, tmp_path: Path, text: str, exit_status, passed: bool
) -> None:  # noqa: ANN001
    path = tmp_path / "csim.log"
    path.write_text(text)
    found = rec.record("csim", path, exit_status, {"git_commit": "c0ffee"})
    assert found["passed"] is passed and found["label"] == rec.LABELS["csim"]
    assert found["git_commit"] == "c0ffee" and found["exit_status"] == exit_status


def test_the_command_saves_the_record(
    rec, default_config_path: Path, tmp_path: Path, capsys
) -> None:  # noqa: ANN001
    path, out = tmp_path / "host.log", tmp_path / "out" / "host.json"
    path.write_text(log())
    args = ["--config", str(default_config_path), "--step", "host", "--log", str(path)]
    assert rec.main([*args, "--exit", "0", "--results", str(out)]) == 0
    saved = json.loads(out.read_text())
    assert saved["step"] == "host" and saved["passed"] and saved["config_sha256"]
    assert "2 set(s), 104 windows, 91234 checks, 0 mismatches" in capsys.readouterr().out
    path.write_text("Segmentation fault\n")
    assert rec.main([*args, "--exit", "139", "--results", str(out)]) == 1
    assert json.loads(out.read_text())["passed"] is False
    assert rec.main([*args, "--log", str(tmp_path / "none.log"), "--results", str(out)]) == 2
