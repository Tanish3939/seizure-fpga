"""Task 10.2: the benchmark (``python -m board.benchmark``) on the stand-in overlay.

The stand-in (tests/board/conftest.py) computes every window with the golden model and
reports fixed cycle counts, so the timings here mean nothing; the tests check what is
measured, how it is summarised and where it is written.
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from board._golden.blob import pack, unpack
from board._golden.vectors import FLAG_RESET_FILTER, run_windows
from board.benchmark import bench, cpu_numpy
from board.benchmark.bench import derive_profile, main, summarize
from seizure.config import config_to_dict, load_config

PER_WINDOW = (
    "ip_cycles_compute",
    "ip_compute",
    "ip_cycles_total",
    "ip_total",
    "infer_end_to_end",
    "c_cpu",
    "c_wall",
    "numpy_cpu",
    "numpy_wall",
)


@pytest.fixture
def deploy(
    tmp_path: Path,
    repo_root: Path,
    overlay_params: dict[str, Any],
    default_config_path: Path,
    fakes: Any,
) -> Path:
    """A deploy folder as ``make deploy`` leaves it, with the sample vector set."""
    root = tmp_path / "deploy"
    fakes.write_overlay(root / "overlay", overlay_params)
    shutil.copytree(repo_root / "vectors" / "sample", root / "vectors" / "sample")
    cfg = load_config(default_config_path)
    info = {"git_commit": "abc", "config_sha256": "def", "seed": 1, "config": config_to_dict(cfg)}
    (root / "deploy_info.json").write_text(json.dumps(info), encoding="utf-8")
    return root


def run(deploy: Path, c_baseline: Path, *extra: str) -> int:
    args = ["--root", str(deploy), "--c-baseline", str(c_baseline)]
    return main([*args, "--windows", "3", "--warmup", "1", *extra])


def read_rows(deploy: Path) -> list[dict[str, str]]:
    with (deploy / "results" / "board_bench.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_every_metric_for_every_count_that_can_run(board, deploy: Path, c_baseline: Path) -> None:
    assert run(deploy, c_baseline) == 0
    rows = read_rows(deploy)
    assert list(rows[0]) == list(bench.CSV_FIELDS)
    for n in (2, 4, 8):
        for metric in PER_WINDOW:
            stats = [
                r["statistic"] for r in rows if (r["metric"], r["n_channels"]) == (metric, str(n))
            ]
            assert stats == list(bench.STATS), (metric, n)
        for metric in ("throughput", "realtime_margin"):
            assert [
                r["statistic"] for r in rows if (r["metric"], r["n_channels"]) == (metric, str(n))
            ] == ["value"]
    loads = {(r["metric"], r["n_channels"]) for r in rows if r["metric"].startswith("load_profile")}
    assert loads == {
        ("load_profile", "8"),
        ("load_profile_cycles_total", "8"),
        ("load_profile_ip", "8"),
    }
    assert all(r["n_channels"] != "1" for r in rows)
    counts = {r["value"] for r in rows if r["statistic"] == "count"}
    assert counts == {"3"}

    record = json.loads((deploy / "results" / "board" / "board_bench.json").read_text())
    assert record["skipped"] == [{"n_channels": 1, "reason": "H1 allows (2, 4, 6, 8) channels"}]
    assert {s["n_channels"]: s["profile"] for s in record["sources"]} == {
        2: "timing-only",
        4: "timing-only",
        8: "trained",
    }
    assert record["c_baseline_exact"] and record["scores_agree"]
    assert (record["git_commit"], record["config_sha256"], record["seed"]) == ("abc", "def", 1)
    assert record["settings"]["changed"] == {"windows": 3, "warmup": 1}
    assert record["settings"]["eval_hop_s"] == 2.0 and record["clock"]["pl_mhz"] == 100.0
    assert record["clock"]["source"].startswith("hw.clock_mhz")
    # The stand-in reports 27,700 compute cycles: 277 µs at 100 MHz.
    medians = {
        r["n_channels"]: r["value"]
        for r in rows
        if (r["metric"], r["statistic"]) == ("ip_compute", "median")
    }
    assert medians == {"2": "277", "4": "277", "8": "277"}
    # The margin is the hop over the p99 end-to-end time.
    wall_us = np.asarray(record["samples"]["8"]["accelerator"]["wall_ns"]) / 1e3
    margin = [r for r in record["rows"] if (r["metric"], r["n_channels"]) == ("realtime_margin", 8)]
    assert margin[0]["value"] == pytest.approx(2.0e6 / np.percentile(wall_us, 99))

    check = json.loads((deploy / "results" / "board" / "cpu_baseline.json").read_text())
    assert check["passed"] and check["git_commit"] == "abc"
    assert [s["status"] for s in check["sets"]] == ["exact"]


def test_trained_only_skips_counts_without_a_profile(board, deploy: Path, c_baseline: Path) -> None:
    assert run(deploy, c_baseline, "--trained-only", "--channels", "4", "8") == 0
    record = json.loads((deploy / "results" / "board" / "board_bench.json").read_text())
    assert [s["n_channels"] for s in record["sources"]] == [8]
    assert record["skipped"] == [{"n_channels": 4, "reason": "no trained profile"}]


def test_a_c_mismatch_fails_the_run(board, deploy: Path, c_baseline: Path) -> None:
    scores = deploy / "vectors" / "sample" / "expected_score.bin"
    data = bytearray(scores.read_bytes())
    data[4] ^= 1  # the second window's score
    scores.write_bytes(bytes(data))
    assert run(deploy, c_baseline, "--channels", "8") == 1
    check = json.loads((deploy / "results" / "board" / "cpu_baseline.json").read_text())
    assert not check["passed"]
    assert check["sets"][0]["first_mismatch"].startswith("window 1, score word 0")


def test_the_hop_and_clock_come_from_the_deployed_config(
    board, deploy: Path, c_baseline: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    info = json.loads((deploy / "deploy_info.json").read_text())
    del info["config"]
    (deploy / "deploy_info.json").write_text(json.dumps(info))
    assert run(deploy, c_baseline) == 2
    assert "make deploy from a Phase 10 checkout" in capsys.readouterr().err


def test_no_c_baseline_is_an_error(board, deploy: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--root", str(deploy), "--windows", "2", "--warmup", "0"]) == 2
    assert "make -C cpu_baseline test" in capsys.readouterr().err


def test_soak_logs_each_run(
    board, deploy: Path, c_baseline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slept = []
    monkeypatch.setattr(bench.time, "sleep", slept.append)
    for target in bench.TARGETS:
        args = ["--root", str(deploy), "--c-baseline", str(c_baseline)]
        assert main([*args, "--soak", "1", "--target", target]) == 0
    assert slept == [1]
    log = json.loads((deploy / "results" / "board" / "soak.json").read_text())
    runs = log["runs"]
    assert [r["target"] for r in runs] == list(bench.TARGETS)
    assert runs[0]["windows"] == 0 and runs[0]["seconds"] == 1
    for r in runs[1:]:
        assert r["windows"] > 0 and r["seconds"] >= 1 and r["windows_per_s"] > 0
        assert r["n_channels"] == 8 and r["profile_id"] == 23002
    assert log["git_commit"] == "abc" and log["task"] == "SPEC.md Task 10.3"


def test_derived_profiles_keep_the_first_input_channels(repo_root: Path) -> None:
    parent = unpack((repo_root / "vectors" / "sample" / "profile.bin").read_bytes())
    child = derive_profile(parent, 2)
    assert child.n_channels == 2 and child.profile_id == parent.profile_id
    assert np.array_equal(child.weights[0], parent.weights[0][:, :2, :])
    for a, b in zip(
        child.weights[1:] + child.biases, parent.weights[1:] + parent.biases, strict=True
    ):
        assert np.array_equal(a, b)
    assert unpack(pack(child)) == child
    for bad in (0, 9):
        with pytest.raises(ValueError):
            derive_profile(parent, bad)


def test_summary_statistics() -> None:
    s = summarize(np.arange(1, 101))
    assert s == {
        "median": 50.5,
        "p95": pytest.approx(95.05),
        "p99": pytest.approx(99.01),
        "mean": 50.5,
        "min": 1.0,
        "max": 100.0,
        "count": 100,
    }


def test_numpy_worker_gives_the_golden_scores(repo_root: Path) -> None:
    sample = repo_root / "vectors" / "sample"
    record = cpu_numpy.run(sample / "profile.bin", sample / "input.bin", windows=5, warmup=2)
    assert record["windows"] == 5 and len(record["cpu_ns"]) == len(record["wall_ns"]) == 5
    profile = unpack((sample / "profile.bin").read_bytes())
    x = cpu_numpy.read_windows(sample / "input.bin", profile.n_channels)
    cycled = x[np.arange(7) % len(x)]
    flags = np.zeros(7, dtype=np.uint32)
    flags[0] = FLAG_RESET_FILTER
    expected, _ = run_windows(profile, cycled, flags)
    assert record["score_sum"] == int(expected.score.sum())


def test_module_entry_point(repo_root: Path) -> None:
    done = subprocess.run(
        [sys.executable, "-m", "board.benchmark", "--help"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0 and "board_bench.csv" in done.stdout
