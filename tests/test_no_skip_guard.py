"""The conftest guard fails any run that skips or xfails tests outside board/vivado (R13)."""

from __future__ import annotations

from pathlib import Path

import pytest

GUARD = Path(__file__).with_name("conftest.py")


def _run(pytester: pytest.Pytester, body: str) -> pytest.RunResult:
    pytester.makeconftest(GUARD.read_text(encoding="utf-8"))
    pytester.makeini("[pytest]\nmarkers =\n    board: board\n    vivado: vivado\n")
    pytester.makepyfile(test_sample=body)
    return pytester.runpytest_subprocess("-p", "no:cacheprovider")


def test_clean_run_passes(pytester: pytest.Pytester) -> None:
    result = _run(pytester, "def test_ok():\n    assert True\n")
    assert result.ret == 0


def test_skip_fails_the_run(pytester: pytest.Pytester) -> None:
    body = (
        "import pytest\n\n"
        "def test_ok():\n    pass\n\n"
        "@pytest.mark.skip(reason='later')\n"
        "def test_skipped():\n    pass\n"
    )
    result = _run(pytester, body)
    assert result.ret == pytest.ExitCode.TESTS_FAILED
    result.stdout.fnmatch_lines(["*skipped or xfailed tests are not allowed*", "*test_skipped*"])


@pytest.mark.parametrize("outcome", ["assert False", "pass"])
def test_xfail_and_xpass_fail_the_run(pytester: pytest.Pytester, outcome: str) -> None:
    body = f"import pytest\n\n@pytest.mark.xfail(reason='flaky')\ndef test_x():\n    {outcome}\n"
    result = _run(pytester, body)
    assert result.ret == pytest.ExitCode.TESTS_FAILED


@pytest.mark.parametrize("marker", ["board", "vivado"])
def test_board_and_vivado_skips_are_allowed(pytester: pytest.Pytester, marker: str) -> None:
    body = (
        "import pytest\n\n"
        f"@pytest.mark.{marker}\n"
        "def test_needs_hardware():\n    pytest.skip('no hardware here')\n"
    )
    result = _run(pytester, body)
    assert result.ret == 0
