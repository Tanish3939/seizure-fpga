"""Shared fixtures, plus the no-skip guard.

Definition of done 1 and R13: ``make test`` must pass with no skipped or xfailed
tests, except tests marked ``board`` or ``vivado``. ``make test`` deselects those
markers. Any other skip, xfail or xpass fails the run here, even when every test
passed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXEMPT_MARKERS = frozenset({"board", "vivado"})

_not_allowed: set[str] = set()


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def default_config_path() -> Path:
    return REPO_ROOT / "configs" / "default.yaml"


@pytest.fixture
def rng(default_config_path: Path) -> np.random.Generator:
    """Random generator seeded from the config seed (R12)."""
    from seizure.config import load_config

    return np.random.default_rng(load_config(default_config_path).seed)


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if EXEMPT_MARKERS & set(report.keywords):
        return
    if report.skipped or hasattr(report, "wasxfail"):
        _not_allowed.add(report.nodeid)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if hasattr(session.config, "workerinput"):
        return  # an xdist worker; the controller sees every report
    if _not_allowed and exitstatus == pytest.ExitCode.OK:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter) -> None:
    if _not_allowed:
        terminalreporter.section("skipped or xfailed tests are not allowed (R13)", red=True)
        for nodeid in sorted(_not_allowed):
            terminalreporter.write_line(f"  {nodeid}")
        terminalreporter.write_line(
            "Only tests marked board or vivado may be skipped. Fix or remove the tests above."
        )
