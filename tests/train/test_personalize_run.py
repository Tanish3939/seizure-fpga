"""The personalisation pipeline end to end on the synthetic dataset (SPEC.md, Phase 6).

chb90 and chb91 have interictal time in every block, so every stage trains. chb92 has
none before its last block (like chb23), so its fine-tuning stages keep stage A and its
reference ``ps`` is missing (decision D62). All tests here share one module fixture, so
they run in one xdist group.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from seizure.cli import main
from seizure.config import Config, config_hashes, load_config
from seizure.data.splits import select_windows
from seizure.eval.metrics import pool_patient
from seizure.golden.blob import unpack
from seizure.personalize.pipeline import (
    PersonalizeError,
    _evaluate,
    _test_rows,
    base_dir,
    calibration_rows,
    golden_scores,
    profile_id_for,
    run_dir,
    run_personalize,
    stage_dir,
    stage_names,
)
from seizure.personalize.report import run_personalize_report
from seizure.train.dataset import CaseData

pytestmark = pytest.mark.xdist_group("phase6_personalize")

#: Short stages for tests: a 4-minute calibration period (chb92's test blocks start after
#: about 10 minutes), AdaBN on its first 2 minutes, and very few epochs.
PERSONALIZE = (
    "personalize.calib_minutes=4",
    "personalize.adabn_minutes=2",
    "personalize.ft_epochs=2",
    "personalize.ft_qat_epochs=1",
    "personalize.base_epoch_windows=1500",
)
STAGES = ("base", "calibA", "ftB1", "ftB2", "ps")


@pytest.fixture(scope="module")
def p_cfg(filtered, fast_overrides: tuple[str, ...]) -> Config:
    """The synthetic dataset's config with short training and short Phase 6 stages."""
    return load_config(filtered.config, [*fast_overrides, *PERSONALIZE])


@pytest.fixture(scope="module")
def personalized(p_cfg: Config) -> dict:
    return run_personalize(p_cfg, jobs=1)


def _metrics(cfg: Config, case: str, stage: str) -> dict:
    return json.loads((stage_dir(cfg, case, stage) / "metrics.json").read_text())


def test_the_stages_are_the_specs(p_cfg: Config) -> None:
    assert stage_names(p_cfg) == STAGES
    assert profile_id_for("chb90", "base", p_cfg) == 90100
    assert profile_id_for("chb90", "ps", p_cfg) == 90104


def test_every_patient_has_every_profile_but_the_missing_reference(personalized, p_cfg) -> None:
    assert personalized["cases"] == ["chb90", "chb91", "chb92"]
    for case in personalized["cases"]:
        for stage in STAGES:
            m = _metrics(p_cfg, case, stage)
            path = stage_dir(p_cfg, case, stage) / "profile.bin"
            if case == "chb92" and stage == "ps":
                assert m["missing"] and not path.exists()
                continue
            profile = unpack(path.read_bytes())  # unpack validates (H4)
            assert profile.profile_id == profile_id_for(case, stage, p_cfg)
            assert m["profile"]["profile_id"] == profile.profile_id
            assert m["config_sha256"] == personalized["config_sha256"]
    row = personalized["patients"]["chb92"]
    assert row["ftB1"]["carried_from"] == "calibA"
    assert row["ftB2"]["carried_from"] == "ftB1"
    assert "missing" in row["ps"]
    for case in ("chb90", "chb91"):
        assert all(personalized["patients"][case][s].get("carried_from") is None for s in STAGES)


def test_a_kept_stage_is_the_previous_profile_under_its_own_id(personalized, p_cfg) -> None:
    calib = unpack((stage_dir(p_cfg, "chb92", "calibA") / "profile.bin").read_bytes())
    for stage in ("ftB1", "ftB2"):
        kept = unpack((stage_dir(p_cfg, "chb92", stage) / "profile.bin").read_bytes())
        assert kept.profile_id != calib.profile_id
        assert all(np.array_equal(a, b) for a, b in zip(kept.weights, calib.weights, strict=True))
        assert kept.input_shift == calib.input_shift
        assert kept.default_alert_thresh == calib.default_alert_thresh


def test_results_come_from_the_golden_model(personalized, p_cfg) -> None:
    """Re-scoring the test blocks with each saved profile reproduces the saved events."""
    for case, stage in (("chb90", "calibA"), ("chb90", "ftB2"), ("chb91", "ps"), ("chb92", "base")):
        m = _metrics(p_cfg, case, stage)
        profile = unpack((stage_dir(p_cfg, case, stage) / "profile.bin").read_bytes())
        data = CaseData(case, p_cfg)
        tests = _test_rows(data, p_cfg)
        rows = np.concatenate([r for _, r in tests])
        scores = golden_scores(profile, data, rows)
        t = m["threshold"]
        evals, patient = _evaluate(
            case, stage, data, tests, scores, t["value"], t["source"], 0.0, 0, p_cfg
        )
        assert [e.events.alarm_times for e in evals] == [
            tuple(e["alarm_times"]) for e in m["evaluations"]
        ]
        assert patient.ioc == pytest.approx(m["patient"]["ioc"])
        assert profile.default_alert_thresh == int(np.floor(t["value"]))


def test_every_stage_scores_the_same_test_blocks(personalized, p_cfg) -> None:
    for case in personalized["cases"]:
        blocks = {
            s: [e["test_block"] for e in _metrics(p_cfg, case, s).get("evaluations", [])]
            for s in STAGES
        }
        n_blocks = len(CaseData(case, p_cfg).blocks)
        for stage, ids in blocks.items():
            if case == "chb92" and stage == "ps":
                continue
            assert ids == list(range(2, n_blocks)), (case, stage)


def test_stage_data_precede_the_test_blocks(personalized, p_cfg) -> None:
    buffer_s = p_cfg.splits.boundary_buffer_min * 60.0
    for case in personalized["cases"]:
        data = CaseData(case, p_cfg)
        first_test = data.blocks[2]
        calib = _metrics(p_cfg, case, "calibA")["calibration"]
        assert calib["end_s"] <= first_test.start_s - buffer_s
        rows = calibration_rows(data.eval_stream, calib["windows"])
        assert data.eval_stream["t_end"][rows[-1]] == calib["end_s"]
        mask = select_windows(data.train_windows, range(2), first_test, buffer_s)
        assert np.all(data.train_windows["t_end"][mask] <= first_test.start_s - buffer_s)


def test_fine_tuning_the_classifier_changes_only_the_fc_layer(personalized, p_cfg) -> None:
    """With ``finetune_layers: [fc]`` the convolutions, their scales and shifts stay those
    of stage A (same model, same calibration windows); only the FC layer moves."""
    calib = unpack((stage_dir(p_cfg, "chb90", "calibA") / "profile.bin").read_bytes())
    tuned = unpack((stage_dir(p_cfg, "chb90", "ftB2") / "profile.bin").read_bytes())
    assert tuned.shifts == calib.shifts and tuned.input_shift == calib.input_shift
    for i in range(3):
        assert np.array_equal(tuned.weights[i], calib.weights[i])
        assert np.array_equal(tuned.biases[i], calib.biases[i])
    m = _metrics(p_cfg, "chb90", "ftB2")
    assert m["finetune"]["trainable"] == ["fc.bias", "fc.weight"]
    assert m["finetune"]["qat_trainable"] == ["fc.bias", "fc.weight"]


def test_quantised_models_agree_with_the_golden_model(personalized, p_cfg) -> None:
    for case, stage in (("chb90", "calibA"), ("chb90", "ftB1"), ("chb91", "ps")):
        a = _metrics(p_cfg, case, stage)["agreement"]
        assert a["windows"] > 0 and a["equal_scores"] == a["windows"]
    for fold in ("xp_chb90", "xp_chb91", "xp_chb92"):
        m = json.loads((base_dir(p_cfg, fold) / "metrics.json").read_text())
        assert m["agreement"]["equal_scores"] == m["agreement"]["windows"] > 0


def test_base_models_hold_out_their_patient(personalized, p_cfg) -> None:
    folds = {b["fold"]: b for b in personalized["base_models"]}
    assert set(folds) == {"xp_chb90", "xp_chb91", "xp_chb92"}
    for name, b in folds.items():
        held = name.removeprefix("xp_")
        assert b["held_out"] == [held] and held not in b["train_cases"]
        assert len(b["train_cases"]) == 2
    m = json.loads((base_dir(p_cfg, "xp_chb90") / "metrics.json").read_text())
    assert m["epoch_windows"] == 1500
    shifts = sorted(v["shift"] for v in m["input_shifts"].values())
    assert m["population_input_shift"] == shifts[0]  # the lower median of two


def test_pooled_results_match_the_stage_metrics(personalized, p_cfg) -> None:
    saved = json.loads((run_dir(p_cfg) / "results.json").read_text())
    for case, row in saved["patients"].items():
        for stage, cell in row.items():
            if "missing" in cell:
                continue
            assert cell["result"] == _metrics(p_cfg, case, stage)["patient"]
    assert personalized["summary"]["ps"]["n_profiles"] == 2
    assert personalized["summary"]["ftB1"]["n_carried"] == 1


def test_a_rerun_resumes_every_job(personalized, p_cfg) -> None:
    files = [
        stage_dir(p_cfg, case, stage) / name
        for case in personalized["cases"]
        for stage in STAGES
        for name in ("metrics.json", "profile.bin")
        if (stage_dir(p_cfg, case, stage) / name).exists()
    ]
    files += [base_dir(p_cfg, f"xp_{c}") / "model.pt" for c in personalized["cases"]]
    before = {f: f.stat().st_mtime_ns for f in files}
    again = run_personalize(p_cfg, jobs=1)
    assert {f: f.stat().st_mtime_ns for f in files} == before  # nothing was rewritten
    assert json.dumps(again["patients"], default=str) == json.dumps(
        personalized["patients"], default=str
    )


def test_two_workers_give_the_same_profiles(personalized, p_cfg, tmp_path) -> None:
    other = p_cfg.model_copy(
        update={"paths": p_cfg.paths.model_copy(update={"results": str(tmp_path / "results")})}
    )
    # Phase 3's shifts and the filter results come along; everything Phase 6 writes is new.
    filt = Path(p_cfg.paths.results) / "filter"
    (tmp_path / "results" / "filter").mkdir(parents=True)
    for f in filt.iterdir():
        if f.is_file():
            (tmp_path / "results" / "filter" / f.name).write_bytes(f.read_bytes())
    twin = run_personalize(other, ["chb91"], jobs=2)
    for stage in STAGES:
        a = (stage_dir(p_cfg, "chb91", stage) / "profile.bin").read_bytes()
        b = (stage_dir(other, "chb91", stage) / "profile.bin").read_bytes()
        assert a == b, stage
    assert twin["patients"]["chb91"] == personalized["patients"]["chb91"]


def test_unknown_cases_are_refused(personalized, p_cfg) -> None:
    with pytest.raises(PersonalizeError, match="not included"):
        run_personalize(p_cfg, ["chb99"], jobs=1)


def test_the_report(personalized, p_cfg, tmp_path) -> None:
    report = tmp_path / "phase6_personalization.md"
    run_personalize_report(p_cfg, report)
    text = report.read_text()
    assert "## The personalisation curve" in text
    assert "figures/phase6_personalization_curve.png" in text
    assert (tmp_path / "figures" / "phase6_personalization_curve.png").stat().st_size > 1000
    for stage in STAGES:
        assert f"| `{stage}` |" in text
    assert "| chb92 | `ps` | – | – | – | – | – | – | – | missing |" in text
    assert "keeps `calibA`" in text
    assert "Research demonstrator, not a medical device." in text


def test_the_report_refuses_a_changed_profile(personalized, p_cfg, tmp_path) -> None:
    path = stage_dir(p_cfg, "chb91", "calibA") / "profile.bin"
    blob = path.read_bytes()
    try:
        path.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
        with pytest.raises(PersonalizeError, match="bad profiles"):
            run_personalize_report(p_cfg, tmp_path / "report.md")
    finally:
        path.write_bytes(blob)


@pytest.mark.parametrize("loads", [True, False])
def test_the_report_reads_results_recorded_before_phase_8(
    personalized, p_cfg, tmp_path, loads: bool
) -> None:
    """Phase 6 ran before Phase 8 added hw.impl_strategy, so its results recorded the hash
    of the config without that key (D63). The report accepts that hash, and no other."""
    path = run_dir(p_cfg) / "results.json"
    text = path.read_text()
    saved = json.loads(text)
    saved["config_sha256"] = config_hashes(p_cfg)[1] if loads else "0" * 64
    try:
        path.write_text(json.dumps(saved))
        if loads:
            run_personalize_report(p_cfg, tmp_path / "report.md")
        else:
            with pytest.raises(PersonalizeError, match="another config"):
                run_personalize_report(p_cfg, tmp_path / "report.md")
    finally:
        path.write_text(text)


def test_the_command(personalized, filtered, fast_overrides, tmp_path, capsys) -> None:
    args = ["personalize", "--config", str(filtered.config), "--jobs", "1"]
    for item in (*fast_overrides, *PERSONALIZE):
        args += ["--set", item]
    args += ["--report", str(tmp_path / "report.md")]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "3 patients, 14 profiles" in out and "median IoC by stage" in out
    assert (tmp_path / "report.md").is_file()


def test_pooling_is_the_harness_pooling(personalized, p_cfg) -> None:
    """The stage result is Phase 2's pooling of the per-block evaluations."""
    case, stage = "chb91", "calibA"
    m = _metrics(p_cfg, case, stage)
    profile = unpack((stage_dir(p_cfg, case, stage) / "profile.bin").read_bytes())
    data = CaseData(case, p_cfg)
    tests = _test_rows(data, p_cfg)
    scores = golden_scores(profile, data, np.concatenate([r for _, r in tests]))
    evals, _ = _evaluate(
        case, stage, data, tests, scores, m["threshold"]["value"], "x", 0.0, 0, p_cfg
    )
    pooled = pool_patient(case, stage, evals, p_cfg)
    assert pooled.n_seizures == m["patient"]["n_seizures"] == len(data.blocks) - 2
    assert pooled.sensitivity == pytest.approx(m["patient"]["sensitivity"])
