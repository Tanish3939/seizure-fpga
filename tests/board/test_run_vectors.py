"""The on-board vector replay (SPEC.md, Task 9.3) against the stand-in board."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from board.verify import run_vectors
from seizure.golden.vectors import write_set


@pytest.fixture
def derived_set(tmp_path: Path, sample_set) -> Path:
    """A second set: the sample's windows under a profile with other FC biases."""
    p = sample_set.profile
    fc = p.biases[-1] + np.array([-300, 700])
    profile = dataclasses.replace(p, profile_id=p.profile_id + 1, biases=(*p.biases[:-1], fc))
    out = tmp_path / "derived"
    write_set(
        out,
        profile,
        sample_set.samples,
        sample_set.flags,
        description="derived",
        source={"kind": "test"},
    )
    return out


def _run(overlay: Path, out: Path, *sets: Path, info: Path | None = None) -> int:
    args = [str(s) for s in sets] + ["--overlay", str(overlay), "--out", str(out)]
    if info is not None:
        args += ["--deploy-info", str(info)]
    return run_vectors.main(args)


def test_two_sets_pass_every_check(
    board, overlay: Path, tmp_path: Path, repo_root: Path, derived_set: Path
) -> None:
    info = tmp_path / "deploy_info.json"
    info.write_text(json.dumps({"git_commit": "abc", "config_sha256": "def", "seed": 1}))
    out = tmp_path / "results"
    assert _run(overlay, out, repo_root / "vectors" / "sample", derived_set, info=info) == 0
    first = json.loads((out / "verify_sample.json").read_text())
    second = json.loads((out / "verify_derived.json").read_text())
    assert first["passed"] and second["passed"] and first["aborted"] is None
    assert {"before load", "corrupted blob", "swap", *run_vectors.PASSES} == set(first["checks"])
    assert {"swap sample -> derived", "swap", *run_vectors.PASSES} == set(second["checks"])
    for record in (first, second):
        for name, check in record["checks"].items():
            assert check["compared"] == check["exact"] > 0, name
            assert check["first_mismatch"] is None
    windows = first["windows"]
    assert first["checks"]["INFER"]["compared"] == windows
    assert first["checks"]["DEBUG_LAYERS"]["compared"] == 5 * windows  # 4 tensors and the score
    assert first["git_commit"] == "abc" and first["config_sha256"] == "def" and first["seed"] == 1
    assert first["overlay"]["arch_id"] == 1 and len(first["overlay"]["sha256"]) == 64
    assert first["set_dir"] == str(repo_root / "vectors" / "sample")
    assert first["cycles_compute"] == {"min": 27_700, "max": 27_700}
    assert len(board.downloads) == 1
    assert board.calls[0].error == 8  # the driver's probe
    assert board.calls[1].error == 7 and board.calls[2].error == 7  # before any load


def test_a_wrong_output_fails_with_its_first_mismatch(
    board, overlay: Path, tmp_path: Path, repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = board._execute
    count = {"infer": 0}

    def wrong(mode: int, *args):  # noqa: ANN002, ANN202
        out, consumed, err = original(mode, *args)
        if mode == 1 and not err:
            count["infer"] += 1
            # The corrupted-blob check makes the first good INFER call; then the INFER pass.
            if count["infer"] == 4:
                out = [(out[0] + 1) & 0xFFFF_FFFF, out[1]]
        return out, consumed, err

    monkeypatch.setattr(board, "_execute", wrong)
    out = tmp_path / "results"
    assert _run(overlay, out, repo_root / "vectors" / "sample") == 1
    record = json.loads((out / "verify_sample.json").read_text())
    assert not record["passed"] and record["aborted"] is None
    infer = record["checks"]["INFER"]
    assert infer["exact"] == infer["compared"] - 1
    mismatch = infer["first_mismatch"]
    assert mismatch["window"] == 2 and mismatch["tensor"] == "score"
    assert mismatch["actual"] == mismatch["expected"] + 1


def test_a_timeout_aborts_and_still_writes_results(
    board, overlay: Path, tmp_path: Path, repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = board._start

    def hang_later() -> None:
        if len(board.calls) >= 12:
            board.hang = True
        original()

    monkeypatch.setattr(board, "_start", hang_later)
    out = tmp_path / "results"
    assert _run(overlay, out, repo_root / "vectors" / "sample") == 1
    record = json.loads((out / "verify_sample.json").read_text())
    assert not record["passed"] and "not done within 50 ms" in record["aborted"]


def test_an_unreadable_set_is_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run_vectors.main([str(tmp_path / "missing")]) == 2
    assert "run_vectors:" in capsys.readouterr().err


def test_runs_as_a_file(repo_root: Path) -> None:
    script = repo_root / "board" / "verify" / "run_vectors.py"
    done = subprocess.run(
        [sys.executable, str(script), "--help"], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    assert "SET_DIR" in done.stdout
