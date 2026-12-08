"""Tests for seizure.train.fp32_report and ``seizure train-report`` (Tasks 4.4 and 4.5)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from seizure.cli import EXIT_NOT_PREREGISTERED, main
from seizure.config import load_config
from seizure.train.baseline import run_baseline
from seizure.train.fp32_report import (
    DIGEST_CHARS,
    ReportError,
    Run,
    choose_variant,
    decision_entry,
    load_run,
    representative,
    run_train_report,
)
from seizure.train.train_fp32 import run_train

CASES = ["chb91", "chb92"]
V0_LAYERS = [
    {"out": 16, "k": 7, "stride": 2, "dilation": 1, "pool": 2},
    {"out": 32, "k": 5, "stride": 2, "dilation": 1, "pool": 2},
    {"out": 32, "k": 3, "stride": 1, "dilation": 1, "pool": 1},
]


@pytest.fixture(scope="module")
def runs(filtered, tmp_path_factory: pytest.TempPathFactory):
    """Two trained runs (v1 and v0) on two cases, and the baseline on the same cases."""
    work = tmp_path_factory.mktemp("runs")
    v1 = work / "run_v1.yaml"
    v1.write_text(
        yaml.safe_dump(
            {
                "extends": str(filtered.config),
                "train": {"epochs_fp32": 2, "early_stop_patience": 1},
            }
        ),
        encoding="utf-8",
    )
    v0 = work / "run_v0.yaml"
    v0.write_text(
        yaml.safe_dump({"extends": str(v1), "model": {"variant": "v0", "layers": V0_LAYERS}}),
        encoding="utf-8",
    )
    for path in (v0, v1):
        run_train(load_config(path), CASES, jobs=1)
    run_baseline(filtered.cfg, CASES, jobs=1, report_path=work / "phase2.md", repeats=5)
    return [str(v0), str(v1)]


def _registered(selection_digest: list[str]):
    """A decisions.md at HEAD that quotes the digest stored in ``selection_digest``."""
    return lambda: "### D49\n\nSelection sha256 `" + selection_digest[0] + "`."


def test_the_choice_reads_validation_only_and_is_hashed(runs) -> None:
    loaded = [load_run(path) for path in runs]
    selection = choose_variant(loaded)
    best = max(loaded, key=lambda r: r.results["validation"]["mean_auc"])
    assert selection["chosen"] == best.label
    assert [e["run"] for e in selection["runs"]] == ["v0, 4 channels", "v1, 4 channels"]
    # Changing any test number leaves the choice and its hash alone (R2).
    blind = [copy.deepcopy(r) for r in loaded]
    for r in blind:
        for scheme in r.results["patients"].values():
            for p in scheme:
                p["n_predicted"] = 0
        r.results["summary"] = {}
        r.results["folds"] = []
    assert choose_variant(blind) == selection
    # Changing a validation number changes the hash.
    other = [copy.deepcopy(r) for r in loaded]
    other[0].results["validation"]["mean_auc"] -= 1e-9
    assert choose_variant(other)["sha256"] != selection["sha256"]


def test_a_tie_goes_to_fewer_parameters(runs) -> None:
    loaded = [load_run(path) for path in runs]
    for r in loaded:
        r.results["validation"]["mean_auc"] = 0.75
    assert choose_variant(loaded)["chosen"] == "v0, 4 channels"  # 6,226 < 8,274 parameters


def test_runs_on_other_folds_or_commits_are_refused(runs) -> None:
    loaded = [load_run(path) for path in runs]
    fewer = copy.deepcopy(loaded[1])
    fewer.results["validation"]["folds"] = fewer.results["validation"]["folds"][1:]
    with pytest.raises(ReportError, match="same folds"):
        choose_variant([loaded[0], fewer])
    moved = copy.deepcopy(loaded[1])
    moved.results["git_commit"] = "0123456789ab"
    with pytest.raises(ReportError, match="different git commits"):
        choose_variant([loaded[0], moved])
    with pytest.raises(ReportError, match="share a variant"):
        choose_variant([loaded[1], loaded[1]])


def test_no_report_until_the_choice_is_committed(filtered, runs, tmp_path) -> None:
    report = tmp_path / "phase4_fp32.md"
    written, selection = run_train_report(
        filtered.cfg, runs, report_path=report, decisions=lambda: "", commit_of=lambda d: None
    )
    assert not written and not report.exists()
    stored = json.loads(
        (Path(filtered.cfg.paths.results) / "fp32" / "selection.json").read_text(encoding="utf-8")
    )
    assert stored == selection
    entry = decision_entry(selection)
    assert selection["sha256"][:DIGEST_CHARS] in entry
    assert f"**{selection['chosen']}**" in entry and "No test result was read" in entry


def test_the_report_once_the_choice_is_committed(filtered, runs, tmp_path) -> None:
    report = tmp_path / "phase4_fp32.md"
    _, selection = run_train_report(
        filtered.cfg, runs, report_path=report, decisions=lambda: "", commit_of=lambda d: None
    )
    digest = [selection["sha256"][:DIGEST_CHARS]]
    written, again = run_train_report(
        filtered.cfg,
        runs,
        report_path=report,
        decisions=_registered(digest),
        commit_of=lambda d: "abc1234",
    )
    assert written and again == selection
    text = report.read_text(encoding="utf-8")
    assert "Research demonstrator, not a medical device." in text
    assert f"Selection sha256 `{digest[0]}`" in text
    assert "(D49) in commit `abc1234`" in text
    assert f"{selection['chosen']} (chosen)" in text
    assert "against the band-power baseline" in text
    for case in CASES:
        assert f"| {case} |" in text
    assert (tmp_path / "figures" / "phase4_training_curves.png").stat().st_size > 10_000
    for heading in ("Variant ablation", "Training curves", "Skipped folds", "per fold"):
        assert heading in text


def test_representative_patients_follow_the_rule(runs) -> None:
    run = load_run(runs[1])
    panels = representative(run)
    per_patient = run.results["validation"]["per_patient_mean_auc"]
    ranked = sorted(per_patient, key=lambda c: (-per_patient[c], c))
    assert [p.case for p in panels] == [ranked[0], ranked[-1]]  # two patients: median = highest
    assert [p.role for p in panels] == ["highest", "lowest"]
    for p in panels:
        folds = sorted(
            (f for f in run.results["validation"]["folds"] if f["case"] == p.case),
            key=lambda f: (-f["val_auc"], f["fold"]),
        )
        assert p.fold == folds[(len(folds) - 1) // 2]["fold"]
        assert p.best_epoch == max(p.history, key=lambda h: h["val_auc"])["epoch"]


def test_a_missing_run_is_explained(filtered, tmp_path) -> None:
    config = tmp_path / "untrained.yaml"
    config.write_text(
        yaml.safe_dump(
            {"extends": str(filtered.config), "paths": {"results": str(tmp_path / "empty")}}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ReportError, match="seizure train"):
        load_run(config)


def test_a_run_from_another_config_is_refused(runs, tmp_path) -> None:
    run = load_run(runs[1])
    assert isinstance(run, Run)
    with pytest.raises(ReportError, match="another config"):
        load_run(runs[1], ["alarms.target_fpr_per_h=0.2"])


def test_the_command_stops_until_the_choice_is_committed(filtered, runs, tmp_path, capsys) -> None:
    # Run from the repository: its committed docs/decisions.md cannot quote this digest.
    report = tmp_path / "phase4_fp32.md"
    args = ["train-report", "--config", str(filtered.config), "--report", str(report)]
    code = main([*args, "--run", runs[0], "--run", runs[1]])
    captured = capsys.readouterr()
    assert code == EXIT_NOT_PREREGISTERED
    assert not report.exists()
    assert "Add this to docs/decisions.md" in captured.out and "<- chosen" in captured.out
    assert "does not quote selection sha256" in captured.err
