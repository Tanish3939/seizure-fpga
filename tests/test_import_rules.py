"""Import rules, checked by reading every import statement.

- R11: code under board/ imports only the standard library, NumPy, pynq and its own
  modules (``board.*``). The one exception is board/_golden/filter_fixed.py, the copy of
  the golden filter, which imports numba only if its numba backend is asked for; the
  board asks for NumPy, and tests/board/test_golden_copies.py checks that numba is never
  imported there.
- src/seizure/golden/ is NumPy-only (numba optional) and imports its siblings
  relatively, so ``make deploy`` can copy it to the board unchanged.
- src/seizure/eval/alarms.py is NumPy-only, so Phase 9 can copy it to the board for the
  stream replay (Task 9.4).
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

STDLIB = frozenset(sys.stdlib_module_names)

RULES: dict[str, frozenset[str]] = {
    "board": frozenset({"numpy", "pynq", "board"}),
    "src/seizure/golden": frozenset({"numpy", "numba"}),
    "src/seizure/eval/alarms.py": frozenset({"numpy"}),
}
#: One file with one more allowed import (see the module docstring).
EXCEPTIONS: dict[str, frozenset[str]] = {"board/_golden/filter_fixed.py": frozenset({"numba"})}


def imported_roots(path: Path) -> set[str]:
    """Top-level names of every absolute import in a Python file."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


@pytest.mark.parametrize("area", sorted(RULES))
def test_imports_stay_inside_the_allowed_set(repo_root: Path, area: str) -> None:
    allowed = STDLIB | RULES[area]
    target = repo_root / area
    files = [target] if target.is_file() else sorted(target.rglob("*.py"))
    assert files, f"no Python files under {area}"
    bad = {}
    for path in files:
        name = path.relative_to(repo_root).as_posix()
        extra = imported_roots(path) - allowed - EXCEPTIONS.get(name, frozenset())
        if extra:
            bad[name] = sorted(extra)
    assert not bad, f"imports outside the standard library and {sorted(RULES[area])}: {bad}"


def test_checker_sees_forbidden_imports(tmp_path: Path) -> None:
    path = tmp_path / "sample.py"
    path.write_text(
        "import os.path\n"
        "import numpy as np\n"
        "import torch\n"
        "from brevitas.nn import QuantConv1d\n"
        "from seizure.config import load_config\n"
        "from . import fixed\n"
        "def f():\n"
        "    import sklearn\n",
        encoding="utf-8",
    )
    found = imported_roots(path)
    assert found == {"os", "numpy", "torch", "brevitas", "seizure", "sklearn"}
    assert found - (STDLIB | RULES["board"]) == {"torch", "brevitas", "seizure", "sklearn"}
