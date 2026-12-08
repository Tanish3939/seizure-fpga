"""End-to-end tests for seizure.train.baseline and ``seizure baseline`` (Tasks 2.4-2.6)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from seizure.cli import EXIT_FAILED, main
from seizure.config import config_hash
from seizure.train import baseline
from seizure.train.baseline import (
    BaselineError,
    calibration_summary,
    fit_scores,
    run_baseline,
    run_case,
)

REPEATS = 20  # random-score repetitions in tests; the command runs CALIBRATION_REPEATS


@pytest.fixture(scope="module")
def outcome(dataset, tmp_path_factory: pytest.TempPathFactory):
    report = tmp_path_factory.mktemp("report") / "phase2_baseline.md"
    results = run_baseline(dataset.cfg, jobs=2, report_path=report, repeats=REPEATS)
    return results, report


def test_results_file_records_provenance_and_every_fold(dataset, outcome) -> None:
    results, _ = outcome
    path = Path(dataset.cfg.paths.results) / "baseline" / "results.json"
    stored = json.loads(path.read_text(encoding="utf-8"))  # strict JSON: no NaN
    assert stored["config_sha256"] == config_hash(dataset.cfg)
    assert stored["seed"] == dataset.cfg.seed
    assert stored["git_commit"]
    assert stored["cases"] == ["chb90", "chb91", "chb92"]
    folds = {(f["case"], f["fold"]) for f in stored["folds"]}
    assert len(folds) == 3 * 5 - 2
    assert all(math.isfinite(f["threshold"]) for f in stored["folds"])
    assert {f["threshold_source"] for f in stored["folds"]} <= {"validation", "training"}
    assert stored["protocol"]["calibration_repeats"] == REPEATS


def test_a_case_without_interictal_training_data_skips_those_folds(outcome) -> None:
    results, _ = outcome
    assert [(s["case"], s["fold"], s["scheme"]) for s in results["skipped"]] == [
        ("chb92", "loso_03", "loso"),
        ("chb92", "chronological", "chronological"),
    ]
    assert all(s["reason"] == "no interictal training windows" for s in results["skipped"])
    loso = {p["case"]: p for p in results["patients"]["loso"]}
    assert loso["chb92"]["n_folds"] == 3 and loso["chb92"]["n_seizures"] == 3
    assert [p["case"] for p in results["patients"]["chronological"]] == ["chb90", "chb91"]


def test_the_baseline_finds_a_preictal_rhythm(outcome) -> None:
    results, _ = outcome
    for patient in results["patients"]["loso"]:
        if patient["case"] == "chb92":
            # Its first three blocks hold no interictal window, so the AUC is undefined.
            # Its blocks also start 5 s before each preictal span, where a chance alarm in
            # the first, barely smoothed windows can hold off the preictal alarm, so its
            # sensitivity is left free. The other cases leave 10 min before each span.
            assert patient["window_auc"] is None
            continue
        assert patient["window_auc"] > 0.95, patient
        assert patient["sensitivity"] == 1.0, patient
        assert patient["significant"], patient
    summary = results["summary"]["loso"]
    assert summary["n_patients"] == 3 and summary["n_significant"] >= 2


def test_random_scores_are_rarely_above_chance(outcome) -> None:
    results, _ = outcome
    check = results["calibration"]
    assert check["repeats"] == REPEATS
    assert check["loso"]["trials"] == 3 * REPEATS
    assert check["chronological"]["trials"] == 2 * REPEATS
    assert check["passed"]


def test_the_report_comes_from_the_results(outcome) -> None:
    results, report = outcome
    text = report.read_text(encoding="utf-8")
    assert "Research demonstrator, not a medical device." in text
    assert f"git commit `{results['git_commit']}`" in text
    for heading in (
        "## Evaluation protocol",
        "## Cross-patient summary",
        "## Leave-one-seizure-out",
        "## Chronological fold",
        "## Random-score check (Task 2.6)",
        "## Skipped folds (decision D28)",
        "## Per-fold thresholds and test events",
    ):
        assert heading in text
    assert "| chb92 | loso_03 | no interictal training windows |" in text
    for case in ("chb90", "chb91", "chb92"):
        assert f"| {case} | " in text
    assert "**Passed**" in text


def test_a_case_runs_the_same_twice(dataset) -> None:
    first = run_case("chb91", dataset.cfg, repeats=3)
    again = run_case("chb91", dataset.cfg, repeats=3)
    assert [f.threshold for f in first.folds] == [f.threshold for f in again.folds]
    assert first.calibration == again.calibration
    assert first.patients == again.patients


def test_only_included_cases_run(dataset, tmp_path: Path) -> None:
    with pytest.raises(BaselineError, match="not included"):
        run_baseline(dataset.cfg, ["chb01"], report_path=tmp_path / "r.md", repeats=1)


def test_a_missing_case_table_is_explained(dataset, tmp_path: Path) -> None:
    from seizure.config import load_config

    cfg = load_config(dataset.config, [f"paths.processed={tmp_path / 'none'}"])
    with pytest.raises(BaselineError, match="make data"):
        run_baseline(cfg, report_path=tmp_path / "r.md", repeats=1)


def test_the_command_writes_the_report(
    dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(baseline, "CALIBRATION_REPEATS", 4)
    report = tmp_path / "report.md"
    args = ["baseline", "--config", str(dataset.config), "--jobs", "1", "--report", str(report)]
    assert main([*args, "--cases", "chb90,chb91"]) == 0
    out = capsys.readouterr().out
    assert "2 patients; LOSO: 2 above chance" in out
    assert "random-score check (4 repeats)" in out and "passed" in out
    assert report.exists()
    assert main([*args, "--cases", "chb05"]) == EXIT_FAILED
    assert "not included" in capsys.readouterr().err


def test_a_failed_random_score_check_fails_the_command(
    dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(baseline, "CALIBRATION_REPEATS", 2)
    real = baseline.calibration_summary

    def failing(trials, alpha, repeats):
        out = real(trials, alpha, repeats)
        out["passed"] = False
        return out

    monkeypatch.setattr(baseline, "calibration_summary", failing)
    report = tmp_path / "report.md"
    args = ["baseline", "--config", str(dataset.config), "--jobs", "1", "--report", str(report)]
    assert main([*args, "--cases", "chb91"]) == EXIT_FAILED
    assert "random-score check failed" in capsys.readouterr().err
    assert "**FAILED**" in report.read_text(encoding="utf-8")


# -- pieces ------------------------------------------------------------------------------


def test_calibration_summary_tests_the_share_against_alpha() -> None:
    fine = calibration_summary({"loso": [True] * 50 + [False] * 950}, 0.05, 100)
    assert fine["loso"]["fraction"] == pytest.approx(0.05)
    lo, hi = fine["loso"]["ci95"]
    assert 0.03 < lo < 0.05 < hi < 0.07  # a two-sided interval around 5% of 1000
    assert fine["loso"]["passed"] and fine["passed"]
    bad = calibration_summary({"loso": [True] * 80 + [False] * 920}, 0.05, 100)
    assert bad["loso"]["p_above_alpha"] < 0.05
    assert not bad["loso"]["passed"] and not bad["passed"]


def test_fit_scores_standardise_on_training_windows_only(rng: np.random.Generator) -> None:
    x = rng.normal(size=(400, 3))
    y = (x[:, 0] + 0.3 * rng.normal(size=400) > 1.0).astype(np.int64)  # imbalanced
    stream = rng.normal(size=(50, 3))
    scores = fit_scores(x, y, stream, seed=1)
    # Scaling comes from the training windows alone (R3): the stream's own statistics,
    # here an extreme extra row, change nothing.
    extreme = fit_scores(x, y, np.vstack([stream, [[1e6, -1e6, 1e6]]]), seed=1)
    assert np.allclose(extreme[:50], scores)
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(class_weight="balanced", max_iter=1000).fit(scaler.transform(x), y)
    assert np.allclose(scores, model.decision_function(scaler.transform(stream)))
