"""R7's guard for the one Siena test (SPEC.md, Task 10.4) and its command."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from seizure import external
from seizure.cli import EXIT_FAILED, main
from seizure.external import FROZEN_TAG, ExternalError, check_frozen, siena_profile_id

IDENTITY = ["-c", "user.name=Test", "-c", "user.email=test@example.invalid"]
NO_SIGNING = ["-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false"]


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), *IDENTITY, *NO_SIGNING, *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    (root / "code.py").write_text("x = 1\n")
    git(root, "add", "code.py")
    git(root, "commit", "-q", "-m", "first")
    return root


def test_no_tag_is_refused(repo: Path) -> None:
    with pytest.raises(ExternalError, match=f"no tag {FROZEN_TAG}"):
        check_frozen(repo)


@pytest.mark.parametrize("annotated", [False, True])
def test_the_tagged_commit_on_a_clean_tree_runs(repo: Path, annotated: bool) -> None:
    git(repo, "tag", *(["-a", "-m", "frozen"] if annotated else []), FROZEN_TAG)
    assert check_frozen(repo) == git(repo, "rev-parse", "HEAD")


@pytest.mark.parametrize("change", ["edit", "untracked", "staged"])
def test_a_dirty_tree_is_refused(repo: Path, change: str) -> None:
    git(repo, "tag", FROZEN_TAG)
    if change == "edit":
        (repo / "code.py").write_text("x = 2\n")
    else:
        (repo / "new.py").write_text("y = 1\n")
        if change == "staged":
            git(repo, "add", "new.py")
    with pytest.raises(ExternalError, match="the working tree is dirty"):
        check_frozen(repo)


def test_a_later_commit_is_refused(repo: Path) -> None:
    git(repo, "tag", FROZEN_TAG)
    (repo / "code.py").write_text("x = 3\n")
    git(repo, "commit", "-q", "-am", "after the freeze")
    with pytest.raises(ExternalError, match=f"HEAD is .*, not {FROZEN_TAG}"):
        check_frozen(repo)


def test_profile_ids_stay_clear_of_chbmit() -> None:
    assert siena_profile_id("PN01", "base") == 501_100
    assert siena_profile_id("PN17", "ftB1") == 517_102


def test_the_command_stops_on_the_guard(
    default_config_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse() -> str:
        raise ExternalError("no tag frozen-v1: test")

    monkeypatch.setattr(external, "check_frozen", refuse)
    monkeypatch.setattr(external, "run_external_test", lambda *a, **k: pytest.fail("ran"))
    assert main(["external-test", "--config", str(default_config_path)]) == EXIT_FAILED
    assert "no tag frozen-v1" in capsys.readouterr().err


def test_the_command_reports_the_share_above_chance(
    default_config_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = []

    def run(cfg: object, *, frozen_commit: str) -> dict:
        calls.append(frozen_commit)
        found = {"n_significant": 2, "n_patients": 5, "alpha": 0.05}
        return {
            "patients": [{}] * 6,
            "dropped": [{}],
            "included": ["PN01"] * 5,
            "results": {f"PN0{i}": {} for i in range(5)},
            "summary": {"base": found, "calibA": found, "ftB1": None},
        }

    monkeypatch.setattr(external, "check_frozen", lambda: "c0ffee")
    monkeypatch.setattr(external, "run_external_test", run)
    assert main(["external-test", "--config", str(default_config_path)]) == 0
    out = capsys.readouterr().out
    assert calls == ["c0ffee"]
    assert "Siena: 7 patients, 1 dropped, 5 included, 5 evaluated" in out
    assert "calibA: 2 of 5 patients above chance at p < 0.05" in out and "ftB1" not in out
