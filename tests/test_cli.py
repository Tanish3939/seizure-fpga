"""Tests for seizure.cli (Phase 0 task 6)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from seizure.cli import EXIT_BAD_CONFIG, EXIT_NOT_IMPLEMENTED, STUBS, main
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
}


def test_stub_list_is_the_spec_list() -> None:
    assert set(STUBS) == SPEC_SUBCOMMANDS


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


@pytest.mark.parametrize("name", sorted(SPEC_SUBCOMMANDS))
def test_stubs_exit_not_implemented(
    default_config_path: Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    assert main([name, "--config", str(default_config_path)]) == EXIT_NOT_IMPLEMENTED
    err = capsys.readouterr().err
    assert "not implemented yet" in err
    assert f"Phase {STUBS[name][0]}" in err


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
        [sys.executable, "-m", "seizure.cli", "download"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == EXIT_NOT_IMPLEMENTED
    assert "Phase 1" in result.stderr
