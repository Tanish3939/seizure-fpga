"""Tests for seizure.eval.metrics (Task 2.4) on a synthetic case built by the Phase 1 code."""

from __future__ import annotations

import logging
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from seizure.config import load_config
from seizure.data.labels import INTERICTAL, PREICTAL, LabelParams, seizure_labels
from seizure.data.splits import make_blocks, make_folds, rows_from_ranges, training_stream_rows
from seizure.data.timeline import Segment, Seizure, Timeline
from seizure.data.windows import WindowParams, build_windows
from seizure.eval import metrics
from seizure.eval.alarms import choose_threshold, raise_alarms, smooth, stream_breaks
from seizure.eval.chance import chance_test
from seizure.eval.events import score_events
from seizure.eval.metrics import (
    evaluate_fold,
    plan_fold,
    pool_patient,
    skip_reason,
    summarize,
)

HOUR = 3600.0
FS = 2.0  # low rate: the evaluation reads window times only, so the case stays small
ONSETS_H = (6.0, 16.0, 26.0, 36.0, 46.0)


@pytest.fixture(scope="module")
def cfg():
    return load_config(Path(__file__).resolve().parents[2] / "configs" / "default.yaml")


@pytest.fixture(scope="module")
def case(cfg):
    """Five seizures 10 h apart over 52 h in two files with a 20 min gap between them."""
    segments = (
        Segment("chb90_01.edf", 0.0, int(30 * HOUR * FS), True, "2000-01-01T00:00:00"),
        Segment("chb90_02.edf", 30 * HOUR + 1200, int(22 * HOUR * FS) - 2400, True, "x"),
    )
    seizures = tuple(Seizure("chb90_01.edf", h * HOUR, h * HOUR + 60) for h in ONSETS_H)
    timeline = Timeline("chb90", FS, ("A", "B"), "x", 0.25, segments, seizures, ())
    params = LabelParams.from_config(cfg)
    flags = seizure_labels(timeline, params)
    blocks = make_blocks(timeline.seizures, flags.scorable_ids, timeline.end_s, params)
    window = round(cfg.data.window_s * FS)
    window_params = WindowParams(
        FS, window, round(cfg.data.train_hop_s * FS), round(cfg.data.eval_hop_s * FS)
    )
    train, stream = build_windows(timeline, flags, params, window_params, blocks)
    folds = make_folds(
        train,
        stream,
        blocks,
        buffer_s=cfg.splits.boundary_buffer_min * 60.0,
        val_fraction=cfg.splits.val_tail_fraction,
        window_samples=window,
    )
    onsets = [z.onset_s for z in timeline.seizures]
    return train, stream, blocks, folds, onsets


@pytest.fixture
def noise(cfg, case):
    _, stream, *_ = case
    return np.random.default_rng(cfg.seed).normal(size=stream.size)


def _plans(case, cfg):
    train, stream, blocks, folds, onsets = case
    return [plan_fold("chb90", f, stream, blocks, onsets, cfg) for f in folds]


# -- plans -------------------------------------------------------------------------------


def test_the_threshold_uses_the_validation_stream_when_it_is_long_enough(case, cfg) -> None:
    _, stream, blocks, folds, onsets = case
    for fold, plan in zip(folds, _plans(case, cfg), strict=True):
        assert plan.threshold_source == "validation"
        assert plan.val_interictal_h >= 1.0
        assert np.array_equal(plan.threshold_rows, rows_from_ranges(fold.val_stream_rows))
        assert np.array_equal(plan.test_rows, rows_from_ranges(fold.test_stream_rows))
        test = blocks[fold.test_block]
        assert test.onset_s not in plan.threshold_onsets
        assert plan.test_onset_s == test.onset_s
        assert len(plan.threshold_onsets) == len(onsets) - 1
        assert plan.all_onsets == tuple(onsets)


def test_short_validation_falls_back_to_training_interictal_scores(
    case, cfg, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _, stream, blocks, folds, onsets = case
    monkeypatch.setattr(metrics, "MIN_VAL_INTERICTAL_H", 1000.0)
    buffer_s = cfg.splits.boundary_buffer_min * 60.0
    with caplog.at_level(logging.WARNING, logger="seizure.eval.metrics"):
        plans = _plans(case, cfg)
    assert sum("training-fold interictal" in r.message for r in caplog.records) == len(folds)
    for fold, plan in zip(folds, plans, strict=True):
        assert plan.threshold_source == "training"
        expected = training_stream_rows(fold, stream, blocks, buffer_s)
        expected = expected[stream["label"][expected] == INTERICTAL]
        assert np.array_equal(plan.threshold_rows, expected)
        assert not np.isin(plan.threshold_rows, plan.test_rows).any()
        assert np.array_equal(
            plan.threshold_breaks, stream_breaks(expected, stream["segment_break"])
        )


def test_a_fold_without_interictal_windows_cannot_be_planned(case, cfg, monkeypatch) -> None:
    _, stream, blocks, folds, onsets = case
    monkeypatch.setattr(metrics, "MIN_VAL_INTERICTAL_H", 1000.0)
    lonely = replace(folds[0], train_blocks=())
    with pytest.raises(ValueError, match="no interictal windows"):
        plan_fold("chb90", lonely, stream, blocks, onsets, cfg)


def test_skip_reason_names_the_missing_class(case) -> None:
    train, stream, _, folds, _ = case
    fold = folds[0]
    assert skip_reason(fold, train, stream) is None
    rows = rows_from_ranges(fold.train_rows)
    only = {
        label: tuple((int(r), int(r) + 1) for r in rows[train["label"][rows] == label])
        for label in (PREICTAL, INTERICTAL)
    }
    assert skip_reason(replace(fold, train_rows=only[INTERICTAL]), train, stream) == (
        "no preictal training windows"
    )
    assert skip_reason(replace(fold, train_rows=only[PREICTAL]), train, stream) == (
        "no interictal training windows"
    )
    assert skip_reason(replace(fold, train_rows=()), train, stream) == (
        "no preictal or interictal training windows"
    )


# -- one fold ----------------------------------------------------------------------------


def test_a_fold_is_the_alarm_pipeline_step_by_step(case, cfg, noise) -> None:
    _, stream, blocks, folds, onsets = case
    for plan in _plans(case, cfg):
        result = evaluate_fold(noise, stream, plan, cfg)
        val = plan.threshold_rows
        thr = choose_threshold(
            noise[val],
            stream["label"][val],
            cfg,
            t_end=stream["t_end"][val],
            segment_break=stream_breaks(val, stream["segment_break"]),
            onsets=plan.threshold_onsets,
        )
        test = stream[plan.test_rows]
        smoothed = smooth(noise[plan.test_rows], plan.test_breaks, cfg.alarms.smooth_windows)
        alarms = raise_alarms(test["t_end"], smoothed, thr, cfg.refractory_s)
        events = score_events(
            alarms,
            test,
            scored_onsets=[plan.test_onset_s],
            all_onsets=onsets,
            sph_s=cfg.labels.sph_min * 60.0,
            sop_s=cfg.labels.sop_min * 60.0,
            hop_s=cfg.data.eval_hop_s,
        )
        assert result.threshold == thr
        assert result.events == events
        assert (result.fold, result.scheme, result.test_block) == (
            plan.fold.name,
            plan.fold.scheme,
            plan.fold.test_block,
        )
        assert result.to_dict()["threshold"] == thr
        assert result.to_dict()["alarm_times"] == list(events.alarm_times)


def test_test_scores_never_move_the_threshold(case, cfg, noise) -> None:
    """R2: the threshold reads only the validation stream."""
    _, stream, *_ = case
    for plan in _plans(case, cfg):
        changed = noise.copy()
        changed[plan.test_rows] += 50.0
        assert evaluate_fold(changed, stream, plan, cfg).threshold == pytest.approx(
            evaluate_fold(noise, stream, plan, cfg).threshold, abs=0
        )
        moved = noise.copy()
        moved[plan.threshold_rows] += 50.0
        assert evaluate_fold(moved, stream, plan, cfg).threshold > 40.0


def test_a_score_that_rises_before_each_seizure_predicts_it(case, cfg, noise) -> None:
    _, stream, *_ = case
    scores = 0.1 * noise + 5.0 * (stream["label"] == PREICTAL)
    results = [evaluate_fold(scores, stream, plan, cfg) for plan in _plans(case, cfg)]
    assert all(r.events.n_predicted == 1 for r in results)
    assert all(r.events.false_alarms == 0 for r in results)
    loso = [r for r in results if r.scheme == "loso"]
    patient = pool_patient("chb90", "loso", loso, cfg)
    assert patient.sensitivity == 1.0
    assert patient.window_auc == pytest.approx(1.0)
    assert patient.p_value < 1e-4 and patient.significant


def test_scores_must_cover_the_stream(case, cfg, noise) -> None:
    _, stream, *_ = case
    with pytest.raises(ValueError, match="one score per stream window"):
        evaluate_fold(noise[:-1], stream, _plans(case, cfg)[0], cfg)


# -- pooling -----------------------------------------------------------------------------


def test_pooling_adds_up_the_folds(case, cfg, noise) -> None:
    _, stream, *_ = case
    results = [evaluate_fold(noise, stream, p, cfg) for p in _plans(case, cfg)]
    loso = [r for r in results if r.scheme == "loso"]
    patient = pool_patient("chb90", "loso", loso, cfg)
    n = sum(r.events.n_predicted for r in loso)
    test_h = sum(r.events.test_h for r in loso)
    tiw = sum(r.events.tiw * r.events.test_h for r in loso) / test_h
    chance = chance_test(5, n, tiw, cfg.labels.sph_min / 60, cfg.labels.sop_min / 60)
    assert (patient.n_folds, patient.n_seizures, patient.n_predicted) == (5, 5, n)
    assert patient.false_alarms == sum(r.events.false_alarms for r in loso)
    assert patient.interictal_h == pytest.approx(sum(r.events.interictal_h for r in loso))
    assert patient.fpr_per_h == pytest.approx(patient.false_alarms / patient.interictal_h)
    assert patient.test_h == pytest.approx(test_h)
    assert patient.tiw == pytest.approx(tiw)
    assert patient.chance_sensitivity == pytest.approx(chance.chance_sensitivity)
    assert patient.p_value == pytest.approx(chance.p_value)
    assert patient.ioc == pytest.approx(n / 5 - chance.chance_sensitivity)
    assert patient.significant == (chance.p_value < cfg.evaluation.alpha)
    labels = np.concatenate([stream["label"][p.test_rows] for p in _plans(case, cfg)[:5]])
    keep = labels >= 0
    scores = np.concatenate([noise[p.test_rows] for p in _plans(case, cfg)[:5]])
    assert patient.window_auc == pytest.approx(roc_auc_score(labels[keep] == 1, scores[keep]))
    assert patient.surrogate_p is None
    assert pool_patient("chb90", "loso", loso, cfg, window_auc=False).window_auc is None


def test_pooling_runs_the_surrogate_test_when_asked(case, cfg, noise) -> None:
    _, stream, *_ = case
    results = [evaluate_fold(noise, stream, p, cfg) for p in _plans(case, cfg)]
    rng = np.random.default_rng(cfg.seed)
    patient = pool_patient("chb90", "loso", results[:5], cfg, surrogates=99, rng=rng)
    assert patient.surrogate_p is not None and 0.01 <= patient.surrogate_p <= 1.0
    with pytest.raises(ValueError, match="seeded generator"):
        pool_patient("chb90", "loso", results[:5], cfg, surrogates=99)
    with pytest.raises(ValueError, match="no folds"):
        pool_patient("chb90", "loso", [], cfg)


def test_the_summary_counts_patients_above_chance_and_takes_medians(case, cfg, noise) -> None:
    _, stream, *_ = case
    results = [evaluate_fold(noise, stream, p, cfg) for p in _plans(case, cfg)]
    base = pool_patient("chb90", "loso", results[:5], cfg)
    patients = [
        replace(base, case="a", sensitivity=0.2, fpr_per_h=0.1, tiw=0.1, significant=True),
        replace(base, case="b", sensitivity=0.6, fpr_per_h=math.nan, tiw=0.3, window_auc=None),
        replace(base, case="c", sensitivity=1.0, fpr_per_h=0.3, tiw=0.2, significant=False),
    ]
    summary = summarize("loso", patients, 0.05)
    assert (summary.n_patients, summary.n_significant) == (3, 1 + int(base.significant))
    assert summary.median_sensitivity == pytest.approx(0.6)
    assert summary.median_fpr_per_h == pytest.approx(0.2)
    assert summary.median_tiw == pytest.approx(0.2)
    assert summary.median_window_auc == pytest.approx(base.window_auc)
    assert summary.n_without_interictal == 1
    assert summary.to_dict()["scheme"] == "loso"
    with pytest.raises(ValueError, match="no patients"):
        summarize("loso", [], 0.05)
