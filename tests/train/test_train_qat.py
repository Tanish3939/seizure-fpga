"""Tests for Phase 5 end to end: ``seizure quant`` and ``seizure vectors`` (Tasks 5.3-5.7).

All tests here share one module fixture (FP32 training, then the INT8 and INT4 QAT runs
on the synthetic dataset), so they run in one xdist group.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from seizure.cli import main
from seizure.config import Config, config_hash
from seizure.data.vectors import EDGE_SETS, PATIENT_WINDOWS, SAMPLE_SET, run_vectors
from seizure.eval.metrics import evaluate_fold, plan_fold
from seizure.golden.arch import ARCH_IDS
from seizure.golden.blob import unpack
from seizure.golden.cnn_int import infer_batch
from seizure.golden.vectors import FILES, FLAG_RESET_FILTER, META, check_set, read_set
from seizure.models.fold_bn import FoldedSeizureNet
from seizure.models.qcnn import QuantSeizureNet
from seizure.train.dataset import CaseData
from seizure.train.quant_report import check_profiles, load_runs, run_quant_report
from seizure.train.train_fp32 import fold_seeds, plan_tasks, run_train
from seizure.train.train_fp32 import run_dir as fp32_run_dir
from seizure.train.train_qat import (
    QuantError,
    alert_threshold,
    int4_config,
    load_fp32,
    profile_coeffs,
    profile_id,
    profile_path,
    qat_seeds,
    run_dir,
    run_qat,
    run_quant,
    run_task,
)

pytestmark = pytest.mark.xdist_group("phase5_quant")


@pytest.fixture(scope="module")
def quantized(fast_cfg):
    """FP32 models on every fold, then both QAT runs (Task 5.3-5.6)."""
    run_train(fast_cfg, jobs=1)
    int8, int4 = run_quant(fast_cfg, jobs=1)
    return fast_cfg, int8, int4


def _relocated(cfg: Config, results: Path) -> Config:
    """``cfg`` writing to ``results``, which sees the filter shifts and the FP32 models."""
    paths = cfg.paths.model_copy(update={"results": str(results)})
    src = Path(cfg.paths.results)
    (results / "filter").mkdir(parents=True)
    (results / "filter" / "results.json").write_bytes(
        (src / "filter" / "results.json").read_bytes()
    )
    (results / "fp32").symlink_to(src / "fp32", target_is_directory=True)
    return cfg.model_copy(update={"paths": paths})


def _scores(folder: Path) -> dict[str, np.ndarray]:
    with np.load(folder / "scores.npz", allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files}


# --------------------------------------------------------------------- the INT8 run


def test_every_trained_fold_has_a_valid_profile(quantized) -> None:
    # SPEC.md, Phase 5 acceptance: every included fold has a valid profile.
    cfg, int8, _ = quantized
    trained = int8["validation"]["folds"]
    assert len(trained) >= 8 and int8["skipped"]
    assert check_profiles(int8) == []
    shifts = {(f["case"], f["trained_as"]): f["input_shift"] for f in int8["folds"]}
    files = sorted(p.name for p in (Path(cfg.paths.results) / "profiles").iterdir())
    assert files == sorted(f"{t['case']}_fold{t['test_block']}.bin" for t in trained)
    for t in trained:
        blob = profile_path(cfg, t["case"], t["test_block"]).read_bytes()
        p = unpack(blob, arch_id=ARCH_IDS[cfg.model.variant], n_channels=cfg.n_channels)
        assert p.profile_id == profile_id(t["case"], t["test_block"])
        assert p.input_shift == shifts[(t["case"], t["fold"])]
        assert np.array_equal(p.filter_coeffs, profile_coeffs(cfg))
        assert all(0 <= s <= 31 for s in p.shifts)
        assert all(int(np.abs(w).max()) <= 127 for w in p.weights)
    skipped = {(s["case"], s["fold"]) for s in int8["skipped"]}
    assert not skipped & {(t["case"], t["fold"]) for t in trained}


def test_int8_scores_come_from_the_golden_model(quantized) -> None:
    # The Phase 5 principle: every INT8 metric comes from golden/cnn_int.py.
    cfg, int8, _ = quantized
    t = int8["validation"]["folds"][0]
    data = CaseData(t["case"], cfg)
    saved = _scores(run_dir(cfg) / t["case"] / f"fold_{t['test_block']}")
    rows, golden = saved["stream_rows"], saved["golden_scores"]
    profile = unpack(profile_path(cfg, t["case"], t["test_block"]).read_bytes())
    expected = np.concatenate(
        [
            infer_batch(profile, x.numpy().astype(np.int64))["score"]
            for _, x in data.x8(data.eval_stream, rows, profile.input_shift, 4096)
        ]
    )
    assert golden.dtype == np.int32 and np.array_equal(golden, expected)
    # The harness ran on exactly those scores.
    onsets = [z.onset_s for z in data.timeline.seizures]
    plan = plan_fold(t["case"], data.fold(t["fold"]), data.eval_stream, data.blocks, onsets, cfg)
    scores = np.full(data.eval_stream.size, np.nan)
    scores[rows] = golden
    ev = evaluate_fold(scores, data.eval_stream, plan, cfg)
    recorded = next(f for f in int8["folds"] if (f["case"], f["fold"]) == (t["case"], t["fold"]))
    assert ev.threshold == recorded["threshold"]
    assert list(ev.events.alarm_times) == recorded["alarm_times"]


def test_brevitas_and_golden_agree_on_every_window(quantized) -> None:
    # Task 5.6 asks for at least 99%; with exact arithmetic the models agree everywhere.
    cfg, int8, _ = quantized
    a = int8["agreement"]
    assert a["scored_windows"] > 0 and a["test_windows"] > 0
    assert a["equal_scores"] == a["scored_windows"]
    assert a["window_decisions_agree"] == a["test_windows"] == a["smoothed_decisions_agree"]
    keys = ("scored_windows", "equal_scores", "test_windows", "window_decisions_agree")
    for key in keys:
        assert a[key] == sum(f[key] for f in a["per_fold"])
    for t in int8["validation"]["folds"]:
        saved = _scores(run_dir(cfg) / t["case"] / f"fold_{t['test_block']}")
        assert np.array_equal(saved["brevitas_scores"], saved["golden_scores"])


def test_the_alert_threshold_is_the_loso_threshold_rounded_down(quantized) -> None:
    _, int8, _ = quantized
    loso = {(f["case"], f["fold"]): f["threshold"] for f in int8["folds"] if f["scheme"] == "loso"}
    for e in int8["exports"]:
        p = unpack(Path(e["path"]).read_bytes())
        assert p.default_alert_thresh == e["default_alert_thresh"]
        assert p.default_alert_thresh == math.floor(loso[(e["case"], e["fold"])])


def test_alert_threshold_keeps_every_integer_decision() -> None:
    rng = np.random.default_rng(0)
    for thr in [*rng.uniform(-1e4, 1e4, 200), -3.0, 0.0, 7.0, -0.5, 0.5]:
        alert = alert_threshold(float(thr))
        s = np.arange(math.floor(thr) - 3, math.floor(thr) + 4)
        assert np.array_equal(s > thr, s > alert), thr
    assert alert_threshold(1e12) == 2**31 - 1
    assert alert_threshold(-1e12) == -(2**31)
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(QuantError, match="not finite"):
            alert_threshold(bad)


def test_profile_ids() -> None:
    assert profile_id("chb05", 3) == 5003
    assert profile_id("chb23", 0) == 23000
    assert profile_id("chb90", 12) == 90012
    with pytest.raises(QuantError, match="chbNN"):
        profile_id("p05", 1)
    with pytest.raises(QuantError, match="three digits"):
        profile_id("chb01", 1000)


def test_exports_record_scales_and_shifts(quantized) -> None:
    _, int8, _ = quantized
    scales = {(t["case"], t["fold"]): t["scales_log2"] for t in int8["validation"]["folds"]}
    for e in int8["exports"]:
        s = scales[(e["case"], e["fold"])]
        for i, shift in enumerate(e["shifts"], start=1):
            assert shift == s[f"out{i}"] - s[f"w{i}"] - s[f"in{i}"]
        assert s["in1"] == 0  # the x8 input has scale 1
        assert len(e["weights_at_limit"]) == 4
        assert all(0.0 <= v <= 1.0 for v in e["weights_at_limit"])


# --------------------------------------------------------------------- the INT4 run


def test_the_int4_run_is_software_only(quantized) -> None:
    cfg, int8, int4 = quantized
    c4 = int4_config(cfg)
    assert int4["run"]["bits"] == "w4a4" and not int4["run"]["golden_scores"]
    assert int4["run"]["fp32_config_sha256"] == config_hash(cfg)
    assert int8["run"]["fp32_config_sha256"] == config_hash(cfg)
    assert "exports" not in int4 and "agreement" not in int4
    assert [(f["case"], f["fold"]) for f in int4["folds"]] == [
        (f["case"], f["fold"]) for f in int8["folds"]
    ]
    t = int4["validation"]["folds"][0]
    out = run_dir(c4) / t["case"] / f"fold_{t['test_block']}"
    saved = _scores(out)
    assert "golden_scores" not in saved
    b = saved["brevitas_scores"]
    assert np.array_equal(b, np.round(b))  # integers times the power-of-two score scale
    state = torch.load(out / "model.pt", weights_only=True)
    assert (state["weight_bits"], state["act_bits"]) == (4, 4)
    q = QuantSeizureNet(FoldedSeizureNet(cfg.model.variant, cfg.n_channels), 4, 4)
    q.load_state_dict(state["state_dict"])
    for layer in [*q.convs, q.fc]:
        assert int(layer.quant_weight().int().abs().max()) <= 7


def test_both_runs_share_seeds_that_differ_from_phase_4(fast_cfg) -> None:
    a = qat_seeds(fast_cfg, "chb90", "loso_00")
    assert a == qat_seeds(int4_config(fast_cfg), "chb90", "loso_00")
    assert a != fold_seeds(fast_cfg, "chb90", "loso_00")
    assert a != qat_seeds(fast_cfg, "chb90", "loso_01")
    assert a != qat_seeds(fast_cfg, "chb91", "loso_00")


# ------------------------------------------------------------------- reproducibility


def test_rerunning_a_fold_reproduces_it_bit_for_bit(quantized, tmp_path) -> None:
    cfg, _, _ = quantized
    other = _relocated(cfg, tmp_path)
    data = CaseData("chb90", other)
    task = next(t for t in plan_tasks(data, other)[0] if t.fold == "loso_01")
    run_task(task, other, run_dir(other), config_hash(cfg))
    first, again = run_dir(cfg) / "chb90" / "fold_1", run_dir(other) / "chb90" / "fold_1"
    a, b = _scores(first), _scores(again)
    assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
    assert (
        profile_path(cfg, "chb90", 1).read_bytes() == profile_path(other, "chb90", 1).read_bytes()
    )
    s1 = torch.load(first / "model.pt", weights_only=True)["state_dict"]
    s2 = torch.load(again / "model.pt", weights_only=True)["state_dict"]
    assert s1.keys() == s2.keys() and all(torch.equal(s1[k], s2[k]) for k in s1)


def test_two_workers_give_the_same_profiles_as_one(quantized, tmp_path) -> None:
    cfg, int8, _ = quantized
    other = _relocated(cfg, tmp_path)
    parallel = run_qat(other, ["chb91"], jobs=2, base=cfg)
    serial = [f for f in int8["folds"] if f["case"] == "chb91"]
    assert [f["threshold"] for f in parallel["folds"]] == [f["threshold"] for f in serial]
    assert [f["alarm_times"] for f in parallel["folds"]] == [f["alarm_times"] for f in serial]
    for e in parallel["exports"]:
        theirs = profile_path(cfg, "chb91", e["test_block"]).read_bytes()
        assert Path(e["path"]).read_bytes() == theirs


def test_a_rerun_resumes_and_redoes_a_fold_whose_profile_changed(quantized, caplog) -> None:
    cfg, int8, _ = quantized
    changed = profile_path(cfg, "chb91", 2)
    original = changed.read_bytes()
    changed.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    kept = run_dir(cfg) / "chb91" / "fold_0" / "model.pt"
    before = kept.stat().st_mtime_ns
    with caplog.at_level(logging.INFO, logger="seizure.train.train_qat"):
        again = run_qat(cfg, jobs=1)
    assert kept.stat().st_mtime_ns == before
    assert "w8a8 chb91 loso_00: resumed" in caplog.text
    assert "w8a8 chb91 loso_02: trained" in caplog.text
    assert changed.read_bytes() == original  # QAT again gives the same blob
    assert again["folds"] == int8["folds"]
    assert again["exports"] == int8["exports"]


def test_a_missing_fp32_model_is_explained(quantized, tmp_path) -> None:
    cfg, _, _ = quantized
    paths = cfg.paths.model_copy(update={"results": str(tmp_path)})
    other = cfg.model_copy(update={"paths": paths})
    (tmp_path / "filter").mkdir()
    src = Path(cfg.paths.results) / "filter" / "results.json"
    (tmp_path / "filter" / "results.json").write_bytes(src.read_bytes())
    with pytest.raises(QuantError, match="no FP32 model .* run `seizure train`"):
        run_qat(other, ["chb91"], jobs=1, base=cfg)


def test_fp32_models_are_checked_against_the_config(quantized) -> None:
    cfg, _, _ = quantized
    data = CaseData("chb91", cfg)
    task = plan_tasks(data, cfg)[0][0]
    shift = data.shifts[data.fold(task.fold).name]
    with pytest.raises(QuantError, match="another config"):
        load_fp32(cfg, task, shift, "0" * 64)
    with pytest.raises(QuantError, match="expected"):
        load_fp32(cfg, task, shift + 1, config_hash(cfg))
    model, sha = load_fp32(cfg, task, shift, config_hash(cfg))
    path = fp32_run_dir(cfg) / task.case / f"fold_{task.index}" / "model.pt"
    assert sha == hashlib.sha256(path.read_bytes()).hexdigest()
    assert not model.training


def test_quant_starts_from_the_int8_config(fast_cfg) -> None:
    with pytest.raises(QuantError, match="must both be 8"):
        run_quant(int4_config(fast_cfg), jobs=1)
    with pytest.raises(QuantError, match="not included"):
        run_qat(fast_cfg, ["chb99"], jobs=1)


# ------------------------------------------------------------------------ the report


def test_the_report(quantized, tmp_path) -> None:
    cfg, int8, _ = quantized
    path = tmp_path / "phase5_quant.md"
    runs = run_quant_report(cfg, path)
    text = path.read_text(encoding="utf-8")
    for heading in (
        "## Method",
        "## Across patients",
        "## Per patient",
        "## Brevitas and golden agreement",
        "## Exported profiles",
    ):
        assert heading in text
    for case in ("chb90", "chb91", "chb92"):
        assert f"| {case} |" in text
    a = int8["agreement"]
    n = a["test_windows"]
    assert f"agree on {n:,} of {n:,} (100.00%). Target: at least 99% (Task 5.6), met." in text
    assert "Weights at ±127" in text
    for e in int8["exports"]:  # every exported shift
        assert f"| {e['case']} | {e['fold']} | {e['profile_id']} | {e['input_shift']} | " in text
    assert runs.int8["run"]["bits"] == "w8a8" and runs.int4["run"]["bits"] == "w4a4"


def test_the_report_refuses_bad_profiles(quantized, tmp_path) -> None:
    _, int8, _ = quantized
    broken = copy.deepcopy(int8)
    e = broken["exports"][0]
    blob = bytearray(Path(e["path"]).read_bytes())
    blob[40] ^= 1
    (tmp_path / "bad.bin").write_bytes(bytes(blob))
    e["path"] = str(tmp_path / "bad.bin")
    problems = check_profiles(broken)
    assert len(problems) == 1 and "error 6" in problems[0]
    broken = copy.deepcopy(int8)
    broken["exports"][1]["sha256"] = "0" * 64
    assert check_profiles(broken) == [
        f"{broken['exports'][1]['path']}: SHA-256 differs from the results file"
    ]
    broken = copy.deepcopy(int8)
    del broken["exports"][0]
    assert "folds without a profile" in check_profiles(broken)[0]


def test_the_report_needs_every_run(quantized, tmp_path) -> None:
    cfg, _, _ = quantized
    paths = cfg.paths.model_copy(update={"results": str(tmp_path)})
    with pytest.raises(QuantError, match="run `seizure train`"):
        load_runs(cfg.model_copy(update={"paths": paths}))


def test_the_command_quantises_and_reports(
    filtered, quantized, fast_args, tmp_path, capsys
) -> None:
    report = tmp_path / "q.md"
    args = ["quant", "--config", str(filtered.config), *fast_args, "--jobs", "1"]
    assert main([*args, "--report", str(report)]) == 0
    out = capsys.readouterr().out
    assert "v1 on 4 channels:" in out and "INT8 profiles" in out
    assert "agree on 100.00% of window decisions" in out
    assert report.is_file()


# ---------------------------------------------------------------------- the vectors


def test_vectors_regenerate_identically(quantized, tmp_path) -> None:
    # SPEC.md, Phase 5 acceptance: the vectors regenerate deterministically.
    cfg, _, _ = quantized
    first = run_vectors(cfg, tmp_path / "a")
    second = run_vectors(cfg, tmp_path / "b")
    assert first["digest_sha256"] == second["digest_sha256"]
    names = [m["name"] for m in first["sets"]]
    patients = names[: -len(EDGE_SETS) - 1]
    assert set(patients) <= {"chb90", "chb91", "chb92"} and len(patients) >= 2
    assert names[len(patients) :] == [*EDGE_SETS, SAMPLE_SET]
    for name in names:
        for file in (*FILES, META):
            a = (tmp_path / "a" / name / file).read_bytes()
            assert a == (tmp_path / "b" / name / file).read_bytes(), (name, file)
        assert check_set(tmp_path / "a" / name) == []
    record = json.loads((Path(cfg.paths.results) / "vectors.json").read_text(encoding="utf-8"))
    assert record["digest_sha256"] == first["digest_sha256"]


def test_patient_sets_hold_their_folds_profile_and_raw_windows(quantized, tmp_path) -> None:
    cfg, _, _ = quantized
    record = run_vectors(cfg, tmp_path)
    for meta in record["sets"]:
        source = meta["source"]
        vs = read_set(tmp_path / meta["name"])
        if source["kind"] == "patient":
            case, block = source["case"], source["test_block"]
            blob = profile_path(cfg, case, block).read_bytes()
            assert (tmp_path / meta["name"] / "profile.bin").read_bytes() == blob
            assert vs.samples.shape == (PATIENT_WINDOWS, cfg.n_channels, 512)
            assert vs.flags.tolist() == [FLAG_RESET_FILTER] + [0] * (PATIENT_WINDOWS - 1)
            timeline = CaseData(case, cfg).timeline
            seg = next(i for i, x in enumerate(timeline.segments) if x.file == source["file"])
            raw = np.load(timeline.cache_path(Path(cfg.paths.interim) / case / "raw", seg))
            a, b = source["start_sample"], source["end_sample"]
            assert np.array_equal(
                vs.samples.transpose(1, 0, 2).reshape(raw.shape[0], -1), raw[:, a:b]
            )
        else:
            assert source["kind"] in ("edge", "sample")
            first_case = record["sets"][0]["source"]["case"]
            assert source["profile_from"] == first_case
    zeros = read_set(tmp_path / "zeros")
    assert not zeros.y16.any() and not zeros.x8.any()
    assert len(set(zeros.score.tolist())) == 1  # every window sees the same all-zero input


def test_the_vectors_command(filtered, quantized, fast_args, tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)  # paths.vectors is relative: keep the repo's vectors/ apart
    assert main(["vectors", "--config", str(filtered.config), *fast_args]) == 0
    out = capsys.readouterr().out
    assert "vector sets" in out and "sha256 over every file" in out
    assert check_set(tmp_path / "vectors" / SAMPLE_SET) == []
