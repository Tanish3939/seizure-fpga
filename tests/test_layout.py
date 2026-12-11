"""The repository matches SPEC.md: layout, ignore rules, Makefile targets, CI and docs (Phase 0)."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest
import yaml

DIRECTORIES = [
    "configs/experiments",
    "docs",
    "src/seizure/data",
    "src/seizure/golden",
    "src/seizure/features",
    "src/seizure/models",
    "src/seizure/train",
    "src/seizure/eval",
    "src/seizure/personalize",
    "hw/scripts",
    "hw/hls/include",
    "hw/hls/src",
    "hw/hls/tb",
    "hw/rtl",  # not in SPEC.md's layout; added in Phase 7 for cycle_counter.v (D73, O7)
    "hw/vivado",
    "board/_golden",
    "board/driver",  # Task 9.2's driver; with board/verify, the task paths (D84, O9)
    "board/verify",  # Tasks 9.3 and 9.4's scripts
    "board/notebooks",
    "cpu_baseline",
    "vectors/sample",
    "results",
    "reports",
    "tests/fixtures",
]

PACKAGES = [
    "src/seizure",
    "src/seizure/data",
    "src/seizure/golden",
    "src/seizure/features",
    "src/seizure/models",
    "src/seizure/train",
    "src/seizure/eval",
    "src/seizure/personalize",
    "board",
    "board/_golden",
    "board/driver",
    "board/verify",
]

FILES = [
    "CLAUDE.md",
    "SPEC.md",
    "README.md",
    "Makefile",
    "pyproject.toml",
    "uv.lock",
    ".python-version",
    ".gitignore",
    ".pre-commit-config.yaml",
    ".github/workflows/ci.yml",
    "configs/default.yaml",
    "configs/experiments/model_v0.yaml",
    "configs/experiments/model_v2.yaml",
    "configs/experiments/ch8.yaml",
    "configs/experiments/sop15.yaml",
    "docs/progress.md",
    "docs/decisions.md",
    "docs/architecture.md",
    "src/seizure/config.py",
    "src/seizure/cli.py",
    "src/seizure/golden/fixed.py",
]

# Every target in the spec's Toolchain table, plus Part C's spelling hls-ip.
MAKE_TARGETS = [
    "setup",
    "test",
    "data",
    "baseline",
    "filter-golden",
    "train",
    "quant",
    "vectors",
    "personalize",
    "hls-csim",
    "hls-cosim",
    "ip",
    "hls-ip",
    "bitstream",
    "deploy",
    "report",
]


@pytest.mark.parametrize("path", DIRECTORIES)
def test_directory_exists(repo_root: Path, path: str) -> None:
    assert (repo_root / path).is_dir()


@pytest.mark.parametrize("path", PACKAGES)
def test_package_has_init(repo_root: Path, path: str) -> None:
    assert (repo_root / path / "__init__.py").is_file()


@pytest.mark.parametrize("path", FILES)
def test_file_exists(repo_root: Path, path: str) -> None:
    assert (repo_root / path).is_file()


@pytest.mark.parametrize(
    ("path", "ignored"),
    [
        ("data/raw/chbmit/chb01/chb01_01.edf", True),
        ("data/interim/chb01/timeline.json", True),
        ("data/processed/chb01/windows.npz", True),
        ("somewhere/else/recording.edf", True),
        ("vectors/chb01_fold0/input.bin", True),
        ("vectors/sample/input.bin", False),
        ("vectors/sample/meta.json", False),
        ("results/fp32/v1/chb01/fold_0/model.pt", True),
        ("results/fp32/v1/chb01/fold_0/scores.npz", True),
        ("results/fp32/v1/chb01/fold_0/metrics.json", False),
        ("results/board_bench.csv", False),
        ("hw/build/out/seizure_accel.bit", True),
        ("hw/build/seizure_accel.bit", True),
        ("hw/build/vivado/seizure_accel.xpr", True),
        ("hw/build/ip/component.xml", True),
        ("src/seizure/config.py", False),
        ("reports/phase2_baseline.md", False),
    ],
)
def test_gitignore(repo_root: Path, path: str, ignored: bool) -> None:
    result = subprocess.run(
        ["git", "check-ignore", "--quiet", "--no-index", path],
        cwd=repo_root,
        check=False,
    )
    assert result.returncode in (0, 1), "git check-ignore failed; is this a git checkout?"
    assert (result.returncode == 0) is ignored


def test_makefile_has_spec_targets(repo_root: Path) -> None:
    text = (repo_root / "Makefile").read_text(encoding="utf-8")
    defined = set(re.findall(r"^([a-z][a-z0-9-]*):", text, re.MULTILINE))
    assert set(MAKE_TARGETS) <= defined


def test_ci_runs_uv_sync_and_make_test_on_ubuntu(repo_root: Path) -> None:
    workflow = yaml.safe_load((repo_root / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    jobs = list(workflow["jobs"].values())
    assert jobs
    for job in jobs:
        assert job["runs-on"].startswith("ubuntu")
        commands = " ".join(step.get("run", "") for step in job["steps"])
        assert "uv sync" in commands
        assert "make test" in commands


def test_python_is_pinned_to_311(repo_root: Path) -> None:
    assert (repo_root / ".python-version").read_text(encoding="utf-8").strip() == "3.11"
    assert 'requires-python = "==3.11.*"' in (repo_root / "pyproject.toml").read_text(
        encoding="utf-8"
    )


def test_readme_says_not_a_medical_device(repo_root: Path) -> None:
    text = (repo_root / "README.md").read_text(encoding="utf-8").lower()
    assert "research demonstrator, not a medical device" in text


def test_claude_md_is_the_spec_block(repo_root: Path) -> None:
    spec = (repo_root / "SPEC.md").read_text(encoding="utf-8")
    match = re.search(r"```markdown\n(# Project instructions for Claude Code\n.*?)```", spec, re.S)
    assert match, "SPEC.md lost the CLAUDE.md block"
    assert (repo_root / "CLAUDE.md").read_text(encoding="utf-8") == match.group(1)


def test_decisions_log_starts_with_pynq_version(repo_root: Path) -> None:
    text = (repo_root / "docs/decisions.md").read_text(encoding="utf-8")
    first_entry = re.search(r"^### (.+)$", text, re.MULTILINE)
    assert first_entry and "PYNQ image" in first_entry.group(1)
