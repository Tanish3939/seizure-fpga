"""``board/_golden`` holds byte-for-byte copies of the golden model (SPEC.md, Phase 9), and
the board's code paths never import numba (R11)."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

GOLDEN = ("arch.py", "blob.py", "cnn_int.py", "filter_fixed.py", "fixed.py", "vectors.py")
COPIES = {name: f"src/seizure/golden/{name}" for name in GOLDEN} | {
    "alarms.py": "src/seizure/eval/alarms.py"
}


@pytest.mark.parametrize("name", sorted(COPIES))
def test_each_copy_matches_its_source(repo_root: Path, name: str) -> None:
    copy = (repo_root / "board" / "_golden" / name).read_bytes()
    source = (repo_root / COPIES[name]).read_bytes()
    assert copy == source, f"board/_golden/{name} differs from {COPIES[name]}: make board-golden"


def test_nothing_else_is_in_the_copies_folder(repo_root: Path) -> None:
    names = {p.name for p in (repo_root / "board" / "_golden").glob("*.py")}
    assert names == set(COPIES) | {"__init__.py"}


def test_make_copies_the_same_files(repo_root: Path) -> None:
    text = (repo_root / "Makefile").read_text(encoding="utf-8")
    block = re.search(r"^BOARD_GOLDEN := (.*?)(?<!\\)\n", text, re.M | re.S)
    assert block is not None
    joined = block.group(1).replace("\\\n", " ")
    prefix = re.search(r"\$\(addprefix ([^,]+),([^)]*)\)", joined)
    assert prefix is not None
    listed = {prefix.group(1) + name for name in prefix.group(2).split()}
    listed |= {w for w in joined[prefix.end() :].split() if w.endswith(".py")}
    assert listed == set(COPIES.values())


def test_the_board_paths_never_import_numba(repo_root: Path) -> None:
    """The driver, both scripts and the ARM's golden scores, in a fresh interpreter."""
    code = f"""
import sys
sys.path.insert(0, {str(repo_root)!r})
from board.driver import seizure_accel
from board.verify import replay_stream, run_vectors
from board._golden.vectors import read_set
vs = read_set({str(repo_root / "vectors" / "sample")!r})
scores = replay_stream.golden_scores(vs.profile, vs.samples, vs.flags)
assert list(scores) == list(vs.score), (list(scores), list(vs.score))
assert "numba" not in sys.modules, "numba was imported"
assert "seizure" not in sys.modules, "host code was imported"
print("ok")
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"
