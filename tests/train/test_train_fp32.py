"""Tests for seizure.train.train_fp32 and ``seizure train`` (Task 4.3)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from seizure.cli import EXIT_FAILED, main
from seizure.config import config_hash
from seizure.models.cnn import SeizureNet1D
from seizure.train.dataset import CaseData, WindowDataset
from seizure.train.train_fp32 import (
    TrainError,
    fold_seeds,
    plan_tasks,
    run_dir,
    run_task,
    run_train,
)


@pytest.fixture(scope="module")
def trained(fast_cfg):
    return fast_cfg, run_train(fast_cfg, jobs=1)


def test_overfits_64_windows_within_300_steps(filtered) -> None:
    # SPEC.md, Phase 4 tests: on 64 windows, loss drops below 0.05 within 300 steps.
    cfg = filtered.cfg
    data = CaseData("chb90", cfg)
    ds = WindowDataset("chb90", "loso_00", "train", cfg, data=data)
    rng = np.random.default_rng(cfg.seed)
    pre, inter = np.flatnonzero(ds.labels == 1), np.flatnonzero(ds.labels == 0)
    index = np.concatenate(
        [rng.choice(pre, 32, replace=False), rng.choice(inter, 32, replace=False)]
    )
    x, y = ds.batch(index)
    torch.manual_seed(cfg.seed)
    model = SeizureNet1D(cfg.model.variant, cfg.n_channels)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )
    model.train()
    losses = []
    for _ in range(300):
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if losses[-1] < 0.05:
            break
    assert losses[-1] < 0.05, f"loss {losses[-1]:.3f} after {len(losses)} steps"


def test_every_fold_is_trained_evaluated_or_skipped(filtered, trained) -> None:
    cfg, results = trained
    path = run_dir(cfg) / "results.json"
    stored = json.loads(path.read_text(encoding="utf-8"))  # strict JSON: no NaN
    assert stored["config_sha256"] == config_hash(cfg)
    assert stored["seed"] == cfg.seed and stored["git_commit"]
    assert stored["note"] == "Research demonstrator, not a medical device."
    seen = {(f["case"], f["fold"]) for f in stored["folds"]}
    seen |= {(s["case"], s["fold"]) for s in stored["skipped"]}
    for case in filtered.cases:
        names = {f.name for f in CaseData(case, cfg).folds}
        assert {fold for c, fold in seen if c == case} == names
    # chb92 has no interictal time before its last block: those folds cannot train (D28).
    assert {(s["case"], s["fold"]) for s in stored["skipped"]} == {
        ("chb92", "loso_03"),
        ("chb92", "chronological"),
    }
    assert set(stored["summary"]) == {"loso", "chronological"}


def test_outputs_of_each_trained_fold(filtered, trained) -> None:
    cfg, results = trained
    for f in results["validation"]["folds"]:
        index = int(f["fold"].split("_")[1])
        out = run_dir(cfg) / f["case"] / f"fold_{index}"
        assert {p.name for p in out.iterdir()} >= {"model.pt", "metrics.json", "scores.npz"}
        metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        history = metrics["history"]
        aucs = [h["val_auc"] for h in history]
        assert metrics["best_epoch"] == 1 + int(np.argmax(aucs))
        assert metrics["best_val_auc"] == max(aucs) == f["val_auc"]
        assert len(history) == metrics["epochs_run"] <= cfg.train.epochs_fp32
        assert metrics["epochs_run"] <= metrics["best_epoch"] + cfg.train.early_stop_patience
        saved = torch.load(out / "model.pt", weights_only=True)
        model = SeizureNet1D(saved["variant"], saved["n_channels"])
        model.load_state_dict(saved["state_dict"])
        with np.load(out / "scores.npz") as scores:
            assert np.all(np.isfinite(scores["stream_scores"]))
            # Stored as float32 (the network's own precision) to save disk.
            assert scores["stream_scores"].dtype == scores["val_scores"].dtype == np.float32
            assert scores["val_rows"].size == scores["val_scores"].size
            # The kept epoch's validation scores give the recorded validation AUC.
            positive = scores["val_labels"] == 1
            assert roc_auc_score(positive, scores["val_scores"]) == pytest.approx(f["val_auc"])


def test_the_chronological_fold_reuses_the_last_loso_model(trained) -> None:
    _, results = trained
    by_name = {(f["case"], f["fold"]): f for f in results["folds"]}
    for case in ("chb90", "chb91"):
        chrono = by_name[(case, "chronological")]
        last = by_name[(case, chrono["trained_as"])]
        assert chrono["trained_as"] == "loso_03" and last["trained_as"] == "loso_03"
        for key in ("threshold", "alarm_times", "n_predicted", "false_alarms", "tiw", "test_h"):
            assert chrono[key] == last[key]
    trained_folds = {(f["case"], f["fold"]) for f in results["validation"]["folds"]}
    assert not any(fold == "chronological" for _, fold in trained_folds)


def test_validation_summary(trained) -> None:
    _, results = trained
    v = results["validation"]
    aucs = [f["val_auc"] for f in v["folds"]]
    assert v["n_folds"] == len(aucs) == 11
    assert v["mean_auc"] == pytest.approx(np.mean(aucs))
    for case, mean in v["per_patient_mean_auc"].items():
        own = [f["val_auc"] for f in v["folds"] if f["case"] == case]
        assert mean == pytest.approx(np.mean(own))
    # The synthetic preictal windows carry a 20 Hz rhythm; even two epochs find it.
    assert v["mean_auc"] > 0.9


def test_arch_and_protocol_are_recorded(trained) -> None:
    cfg, results = trained
    run = results["run"]
    assert run["arch"]["parameters"] == 8274 and run["batchnorm_parameters"] == 160
    training = results["protocol"]["training"]
    assert training["device"] == "cpu" and training["threads"] == 1 and training["deterministic"]
    assert training["max_epochs"] == cfg.train.epochs_fp32


def test_rerunning_a_fold_reproduces_its_scores_bit_for_bit(filtered, trained, tmp_path) -> None:
    # SPEC.md, Phase 4 tests: re-running one fold on CPU reproduces its scores bit for bit.
    cfg, _ = trained
    data = CaseData("chb90", cfg)
    task = next(t for t in plan_tasks(data, cfg)[0] if t.fold == "loso_01")
    run_task(task, cfg, tmp_path)
    first = run_dir(cfg) / "chb90" / "fold_1"
    again = tmp_path / "chb90" / "fold_1"
    with np.load(first / "scores.npz") as a, np.load(again / "scores.npz") as b:
        for key in a.files:
            assert np.array_equal(a[key], b[key]), key
    m1 = json.loads((first / "metrics.json").read_text(encoding="utf-8"))
    m2 = json.loads((again / "metrics.json").read_text(encoding="utf-8"))
    strip = ("seconds", "generated_utc")
    h1 = [{k: v for k, v in h.items() if k not in strip} for h in m1["history"]]
    h2 = [{k: v for k, v in h.items() if k not in strip} for h in m2["history"]]
    assert h1 == h2
    s1 = torch.load(first / "model.pt", weights_only=True)["state_dict"]
    s2 = torch.load(again / "model.pt", weights_only=True)["state_dict"]
    assert all(torch.equal(s1[k], s2[k]) for k in s1)


def test_two_workers_give_the_same_results_as_one(filtered, trained, tmp_path) -> None:
    cfg, results = trained
    paths = cfg.paths.model_copy(update={"results": str(tmp_path)})
    other = cfg.model_copy(update={"paths": paths})
    filter_results = Path(cfg.paths.results) / "filter" / "results.json"
    (tmp_path / "filter").mkdir()
    (tmp_path / "filter" / "results.json").write_bytes(filter_results.read_bytes())
    parallel = run_train(other, ["chb91"], jobs=2)
    serial = [f for f in results["folds"] if f["case"] == "chb91"]
    assert [f["threshold"] for f in parallel["folds"]] == [f["threshold"] for f in serial]
    assert [f["alarm_times"] for f in parallel["folds"]] == [f["alarm_times"] for f in serial]


def test_a_rerun_resumes_finished_folds(filtered, trained, caplog) -> None:
    cfg, results = trained
    model = run_dir(cfg) / "chb91" / "fold_0" / "model.pt"
    before = model.stat().st_mtime_ns
    with caplog.at_level(logging.INFO, logger="seizure.train.train_fp32"):
        again = run_train(cfg, ["chb91"], jobs=1)
    assert model.stat().st_mtime_ns == before
    assert "resumed" in caplog.text and " trained," not in caplog.text
    serial = [f for f in results["folds"] if f["case"] == "chb91"]
    assert again["folds"] == serial


def test_seeds_depend_on_case_and_fold_only(filtered) -> None:
    cfg = filtered.cfg
    a = fold_seeds(cfg, "chb90", "loso_00")
    assert a == fold_seeds(cfg.model_copy(update={"model": cfg.model}), "chb90", "loso_00")
    assert a != fold_seeds(cfg, "chb90", "loso_01")
    assert a != fold_seeds(cfg, "chb91", "loso_00")
    assert len({a.python, a.torch, a.augment, a.sampler}) == 4


def test_only_included_cases_run(fast_cfg) -> None:
    with pytest.raises(TrainError, match="not included"):
        run_train(fast_cfg, ["chb99"], jobs=1)


def test_the_command_trains_and_summarises(filtered, tmp_path, capsys) -> None:
    code = main(
        [
            "train",
            "--config",
            str(filtered.config),
            "--set",
            "train.epochs_fp32=1",
            "--cases",
            "chb91",
            "--jobs",
            "1",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "v1 on 4 channels: 4 folds trained in 1 cases" in out
    assert "mean validation window AUC" in out


def test_the_command_explains_a_missing_cache(dataset, tmp_path, capsys) -> None:
    config = tmp_path / "nocache.yaml"
    config.write_text(
        f"extends: {dataset.config}\npaths:\n  results: {tmp_path / 'results'}\n", encoding="utf-8"
    )
    assert main(["train", "--config", str(config), "--jobs", "1"]) == EXIT_FAILED
    assert "filter-golden" in capsys.readouterr().err
