"""Import rules, checked by reading every import statement.

- R11: code under board/ imports only the standard library, NumPy and pynq.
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
    "board": frozenset({"numpy", "pynq"}),
    "src/seizure/golden": frozenset({"numpy", "numba"}),
    "src/seizure/eval/alarms.py": frozenset({"numpy"}),
}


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
    bad = {
        str(path.relative_to(repo_root)): sorted(imported_roots(path) - allowed)
        for path in files
        if imported_roots(path) - allowed
    }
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
