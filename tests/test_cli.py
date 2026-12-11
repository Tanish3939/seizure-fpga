"""Tests for seizure.cli (Phase 0 task 6)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from seizure.cli import EXIT_BAD_CONFIG, EXIT_FAILED, EXIT_NOT_IMPLEMENTED, STUBS, main
from seizure.config import config_hash, config_to_dict, load_config

SPEC_SUBCOMMANDS = {
    "download",
    "build-data",
    "baseline",
    "filter-golden",
    "train",
    "quant",
    "vectors",
    "personalize",
    "report",
    "external-test",
    "export-stream",
    "board-compare",
}


BUILT = {
    "download",
    "build-data",
    "baseline",
    "filter-golden",
    "train",
    "quant",
    "vectors",
    "personalize",
    "export-stream",
    "board-compare",
    "external-test",
    "report",
}
#: Built commands without --cases and --jobs.
NO_JOBS = {"vectors", "export-stream", "board-compare", "external-test", "report"}
EXTRA = {
    "config",
    "train-report",
    "deploy-manifest",
    "bench-host",
}  # commands SPEC.md does not list


def test_stub_list_is_the_spec_list_minus_built_commands() -> None:
    assert set(STUBS) == SPEC_SUBCOMMANDS - BUILT


def test_every_spec_command_is_reachable() -> None:
    from seizure.cli import build_parser

    sub = next(a for a in build_parser()._actions if isinstance(a, argparse._SubParsersAction))
    assert set(sub.choices) == SPEC_SUBCOMMANDS | EXTRA


def test_config_command_prints_resolved_config_and_hash(
    default_config_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["config", "--config", str(default_config_path)]) == 0
    out = capsys.readouterr().out
    cfg = load_config(default_config_path)
    assert yaml.safe_load(out) == config_to_dict(cfg)
    assert out.rstrip().endswith(f"# sha256: {config_hash(cfg)}")


def test_config_command_applies_overrides(
    default_config_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["config", "--config", str(default_config_path), "--set", "labels.sop_min=15"]
    assert main([*args, "--set", "seed=7"]) == 0
    printed = yaml.safe_load(capsys.readouterr().out)
    assert printed["labels"]["sop_min"] == 15
    assert printed["seed"] == 7


def test_a_stub_exits_not_implemented(
    default_config_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every spec command is built; the stub handler stays for any added later."""
    from seizure.cli import _stub
    from seizure.config import load_config

    assert not STUBS
    handler = _stub("later", 12)
    assert handler(load_config(default_config_path), argparse.Namespace()) == EXIT_NOT_IMPLEMENTED
    err = capsys.readouterr().err
    assert "not implemented yet" in err and "Phase 12" in err


def test_bad_config_exits_2(default_config_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["train", "--config", str(default_config_path), "--set", "model.varient=v0"])
    assert code == EXIT_BAD_CONFIG
    assert "unknown config key" in capsys.readouterr().err


def test_unknown_command_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["fly"])
    assert excinfo.value.code == 2


def test_default_config_path_is_relative_to_repo_root(
    repo_root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(repo_root)
    assert main(["config"]) == 0
    assert "# sha256:" in capsys.readouterr().out


def test_module_entry_point(repo_root: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "seizure.cli", "config"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "# sha256:" in result.stdout


@pytest.mark.parametrize(
    "args",
    [
        ["--cases", "chb1"],
        ["--cases", "chb01,patient2"],
        ["--cases", ","],
        ["--jobs", "0"],
        ["--jobs", "-2"],
        ["--jobs", "four"],
    ],
)
@pytest.mark.parametrize("command", sorted(BUILT - NO_JOBS))
def test_case_and_job_flags_are_checked(
    command: str, args: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main([command, *args])
    assert excinfo.value.code == 2
    assert "expected" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("dataset", "url", "folder"),
    [
        ("chbmit", "https://physionet.org/files/chbmit/1.0.0/", "raw_chbmit"),
        ("siena", "https://physionet.org/files/siena-scalp-eeg/1.0.0/", "raw_siena"),
    ],
)
def test_download_mirrors_the_configured_dataset(
    default_config_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    dataset: str,
    url: str,
    folder: str,
) -> None:
    """``data.dataset`` picks the release: Siena arrived in Phase 10 (Task 10.4)."""
    from seizure.data import download

    calls = []

    def fake_mirror(base_url: str, dest: Path, cases: object, *, jobs: int) -> object:
        calls.append((base_url, Path(dest), cases, jobs))
        return download.MirrorResult(3, 0, 0, 3, 1500)

    monkeypatch.setattr(download, "mirror", fake_mirror)
    sets = [f"data.dataset={dataset}", f"paths.{folder}={tmp_path / 'raw'}"]
    args = ["download", "--config", str(default_config_path), "--cases", "PN01"]
    code = main([*args, *(a for kv in sets for a in ("--set", kv))])
    assert code == 0
    assert calls == [(url, tmp_path / "raw", ("PN01",), calls[0][3])]
    assert "3 files verified" in capsys.readouterr().out


def test_build_data_refuses_siena(
    default_config_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = tmp_path / "r.md"
    args = ["build-data", "--config", str(default_config_path), "--report", str(report)]
    assert main([*args, "--set", "data.dataset=siena"]) == EXIT_FAILED
    assert "CHB-MIT only" in capsys.readouterr().err
    assert not report.exists()


def test_filter_golden_needs_built_data(
    default_config_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = tmp_path / "r.md"
    args = ["filter-golden", "--config", str(default_config_path), "--report", str(report)]
    sets = ["--set", f"paths.processed={tmp_path / 'processed'}"]
    sets += ["--set", f"paths.interim={tmp_path / 'interim'}"]
    assert main([*args, *sets]) == EXIT_FAILED
    assert "make data" in capsys.readouterr().err
    assert not report.exists()
