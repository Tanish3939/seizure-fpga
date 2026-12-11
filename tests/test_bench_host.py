"""Task 10.1, third bullet: the FP32 model timed on the development PC (``seizure
bench-host``), labelled as a different machine."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from seizure.bench_host import run_bench_host
from seizure.cli import main
from seizure.config import load_config
from seizure.models.cnn import SeizureNet1D


def test_times_the_network_per_window_and_says_where(
    default_config_path: Path, tmp_path: Path
) -> None:
    cfg = load_config(default_config_path, [f"paths.results={tmp_path}"])
    trained = tmp_path / "fp32" / "v1" / "chb99" / "fold_0" / "model.pt"
    trained.parent.mkdir(parents=True)
    torch.save({"state_dict": SeizureNet1D("v1", 8).state_dict(), "n_channels": 8}, trained)
    record = run_bench_host(cfg, windows=4, warmup=1)
    assert record["skipped"] == [{"n_channels": 1, "reason": "the network takes (2, 4, 6, 8)"}]
    assert [r["n_channels"] for r in record["runs"]] == [2, 4, 8]
    origins = [r["model"] for r in record["runs"]]
    assert origins == ["untrained (timing only)", "untrained (timing only)", str(trained)]
    for run in record["runs"]:
        assert len(run["samples"]["cpu_ns"]) == len(run["samples"]["wall_ns"]) == 4
        assert run["cpu_us"]["count"] == 4 and run["cpu_us"]["min"] > 0
    assert record["machine"]["label"] == "development PC, not the board"
    assert record["machine"]["threads"] == 1 and torch.get_num_threads() >= 1
    saved = json.loads((tmp_path / "bench_host.json").read_text())
    assert saved["config_sha256"] and saved["seed"] == cfg.seed and "git_commit" in saved


def test_cli(default_config_path: Path, tmp_path: Path, capsys) -> None:  # noqa: ANN001
    args = [
        "bench-host",
        "--config",
        str(default_config_path),
        "--set",
        f"paths.results={tmp_path}",
    ]
    assert main([*args, "--windows", "2", "--warmup", "0"]) == 0
    out = capsys.readouterr().out
    assert "FP32, 8 channels" in out and "the development PC, not the board" in out
