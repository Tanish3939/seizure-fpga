"""Fold evaluation, pooling per patient and the cross-patient summary (SPEC.md, Task 2.4).

A model gives one score per window of a case's evaluation stream. Each fold is then
evaluated in two steps:

1. Threshold (Task 2.1): :func:`seizure.eval.alarms.search_threshold` on the fold's
   validation stream or, when that holds under :data:`MIN_VAL_INTERICTAL_H` of
   interictal time, on the interictal windows of the fold's training-fold stream, with a
   warning in the log. Seizure onsets inside the test block are not shown to it (R2).
2. Test: smooth the scores of the test block, raise alarms at that threshold and score
   the events (:func:`seizure.eval.events.score_events`). The scored seizure is the test
   block's own.

Per patient, the LOSO test blocks are disjoint, so their seizures, alarms and times add
up, and time in warning pools as total warning time over total test time. The chance
comparison runs on the pooled numbers; a patient is above chance when ``p < alpha``.
Window AUC is secondary (R4): it pools the raw scores of the test windows labelled
preictal or interictal across the folds. The chronological fold is pooled on its own.
Folds whose training windows lack a class cannot train and are skipped (decision D28).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

import numpy as np
from sklearn.metrics import roc_auc_score

from seizure.config import Config
from seizure.data.labels import INTERICTAL, PREICTAL
from seizure.data.splits import (
    Block,
    Fold,
    fold_class_counts,
    rows_from_ranges,
    training_stream_rows,
)
from seizure.eval.alarms import (
    MIN_VAL_INTERICTAL_H,
    interictal_hours,
    raise_alarms,
    search_threshold,
    smooth,
    stream_breaks,
)
from seizure.eval.chance import SurrogateStream, chance_test, surrogate_test
from seizure.eval.events import EventResult, score_events, stream_time

__all__ = [
    "SCHEMES",
    "FoldEval",
    "FoldPlan",
    "PatientResult",
    "SkippedFold",
    "Summary",
    "evaluate_fold",
    "evaluate_test",
    "plan_fold",
    "pool_patient",
    "skip_reason",
    "summarize",
]

log = logging.getLogger(__name__)

SCHEMES = ("loso", "chronological")


@dataclass(frozen=True)
class SkippedFold:
    case: str
    fold: str
    scheme: str
    reason: str


@dataclass(frozen=True)
class FoldPlan:
    """What a fold's evaluation reads, worked out once per fold."""

    case: str
    fold: Fold
    test_onset_s: float  # onset of the test block's seizure
    threshold_source: str  # "validation" or "training"
    val_interictal_h: float  # interictal hours of the validation stream
    threshold_rows: np.ndarray  # eval_stream rows the threshold is chosen on
    threshold_breaks: np.ndarray
    threshold_onsets: tuple[float, ...]  # every onset outside the test block
    test_rows: np.ndarray
    test_breaks: np.ndarray
    all_onsets: tuple[float, ...]


@dataclass(frozen=True)
class FoldEval:
    """One fold's threshold and test events."""

    case: str
    fold: str
    scheme: str
    test_block: int
    threshold: float
    threshold_source: str
    threshold_interictal_h: float  # interictal hours the threshold was chosen on
    threshold_false_alarms: int  # false alarms there, at the threshold
    val_interictal_h: float
    events: EventResult
    # For pooling only; not written to the results file.
    test_starts: np.ndarray = field(repr=False, compare=False)
    test_ends: np.ndarray = field(repr=False, compare=False)
    test_scores: np.ndarray = field(repr=False, compare=False)
    test_labels: np.ndarray = field(repr=False, compare=False)

    def to_dict(self) -> dict[str, object]:
        events = self.events
        return {
            "case": self.case,
            "fold": self.fold,
            "scheme": self.scheme,
            "test_block": self.test_block,
            "threshold": self.threshold,
            "threshold_source": self.threshold_source,
            "threshold_interictal_h": self.threshold_interictal_h,
            "threshold_false_alarms": self.threshold_false_alarms,
            "val_interictal_h": self.val_interictal_h,
            "n_seizures": events.n_seizures,
            "n_predicted": events.n_predicted,
            "false_alarms": events.false_alarms,
            "interictal_h": events.interictal_h,
            "fpr_per_h": events.fpr_per_h,
            "test_h": events.test_h,
            "tiw": events.tiw,
            "alarm_times": list(events.alarm_times),
        }


@dataclass(frozen=True)
class PatientResult:
    """Pooled event-level result of one patient under one scheme (R4)."""

    case: str
    scheme: str
    n_folds: int
    n_seizures: int
    n_predicted: int
    sensitivity: float
    false_alarms: int
    interictal_h: float
    fpr_per_h: float  # NaN without interictal test time
    test_h: float
    tiw: float
    chance_sensitivity: float
    ioc: float
    p_value: float
    significant: bool  # p_value < evaluation.alpha
    window_auc: float | None  # secondary; None when the test windows hold one class
    surrogate_p: float | None  # None unless evaluation.surrogates > 0

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class Summary:
    """Across patients, for one scheme (Task 2.4)."""

    scheme: str
    n_patients: int
    n_significant: int
    alpha: float
    median_sensitivity: float
    median_fpr_per_h: float  # over patients with interictal test time
    median_tiw: float
    median_window_auc: float | None
    n_without_interictal: int  # patients whose test time holds no interictal window

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def skip_reason(fold: Fold, train_windows: np.ndarray, eval_stream: np.ndarray) -> str | None:
    """Why a fold cannot be trained, or None (decision D28)."""
    counts = fold_class_counts(fold, train_windows, eval_stream)
    missing = [name for name in ("preictal", "interictal") if counts[f"train_{name}"] == 0]
    if missing:
        return f"no {' or '.join(missing)} training windows"
    return None


def plan_fold(
    case: str,
    fold: Fold,
    eval_stream: np.ndarray,
    blocks: Sequence[Block],
    onsets: Sequence[float],
    cfg: Config,
) -> FoldPlan:
    """Choose the rows a fold's threshold and test use; ``onsets`` are every seizure onset."""
    test = next(b for b in blocks if b.id == fold.test_block)
    hop = cfg.data.eval_hop_s
    labels = eval_stream["label"]
    val_rows = rows_from_ranges(fold.val_stream_rows)
    val_h = interictal_hours(labels[val_rows], hop)
    if val_h >= MIN_VAL_INTERICTAL_H:
        source, rows = "validation", val_rows
    else:
        pool = training_stream_rows(
            fold, eval_stream, blocks, cfg.splits.boundary_buffer_min * 60.0
        )
        source, rows = "training", pool[labels[pool] == INTERICTAL]
        log.warning(
            "%s %s: validation holds %.2f interictal h (under %g h); the threshold is chosen "
            "on %.2f h of training-fold interictal scores (Task 2.1)",
            case,
            fold.name,
            val_h,
            MIN_VAL_INTERICTAL_H,
            interictal_hours(labels[rows], hop),
        )
    if not np.any(labels[rows] == INTERICTAL):
        raise ValueError(f"{case} {fold.name}: no interictal windows to choose a threshold on")
    test_rows = rows_from_ranges(fold.test_stream_rows)
    breaks = eval_stream["segment_break"]
    return FoldPlan(
        case=case,
        fold=fold,
        test_onset_s=test.onset_s,
        threshold_source=source,
        val_interictal_h=val_h,
        threshold_rows=rows,
        threshold_breaks=stream_breaks(rows, breaks),
        threshold_onsets=tuple(t for t in onsets if not test.start_s <= t < test.end_s),
        test_rows=test_rows,
        test_breaks=stream_breaks(test_rows, breaks),
        all_onsets=tuple(onsets),
    )


def evaluate_fold(
    scores: np.ndarray, eval_stream: np.ndarray, plan: FoldPlan, cfg: Config
) -> FoldEval:
    """Threshold, alarms and events of one fold, from one score per ``eval_stream`` row.

    Only the rows the plan names are read, so the others may hold anything.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (eval_stream.size,):
        raise ValueError(
            f"expected one score per stream window ({eval_stream.size}), got {scores.shape}"
        )
    hop = cfg.data.eval_hop_s
    sph_s, sop_s = cfg.labels.sph_min * 60.0, cfg.labels.sop_min * 60.0
    rows = plan.threshold_rows
    choice = search_threshold(
        scores[rows],
        eval_stream["label"][rows],
        eval_stream["t_end"][rows],
        plan.threshold_breaks,
        smooth_windows=cfg.alarms.smooth_windows,
        target_fpr_per_h=cfg.alarms.target_fpr_per_h,
        refractory_s=cfg.refractory_s,
        hop_s=hop,
        sph_s=sph_s,
        sop_s=sop_s,
        onsets=plan.threshold_onsets,
    )
    return evaluate_test(
        scores,
        eval_stream,
        plan.test_rows,
        cfg,
        threshold=choice.threshold,
        case=plan.case,
        fold=plan.fold.name,
        scheme=plan.fold.scheme,
        test_block=plan.fold.test_block,
        test_onset_s=plan.test_onset_s,
        all_onsets=plan.all_onsets,
        threshold_source=plan.threshold_source,
        threshold_interictal_h=choice.interictal_h,
        threshold_false_alarms=choice.false_alarms,
        val_interictal_h=plan.val_interictal_h,
    )


def evaluate_test(
    scores: np.ndarray,
    eval_stream: np.ndarray,
    test_rows: np.ndarray,
    cfg: Config,
    *,
    threshold: float,
    case: str,
    fold: str,
    scheme: str,
    test_block: int,
    test_onset_s: float,
    all_onsets: Sequence[float],
    threshold_source: str,
    threshold_interictal_h: float,
    threshold_false_alarms: int,
    val_interictal_h: float,
) -> FoldEval:
    """Alarms and events of one test block at a given threshold.

    ``scores`` hold one score per ``eval_stream`` row; only ``test_rows`` (the block's
    settled windows, in time order) are read. Smoothing restarts where those rows jump
    or a segment starts. Phase 6 scores every stage of a patient this way, each with the
    threshold its stage chose.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (eval_stream.size,):
        raise ValueError(
            f"expected one score per stream window ({eval_stream.size}), got {scores.shape}"
        )
    hop = cfg.data.eval_hop_s
    sph_s, sop_s = cfg.labels.sph_min * 60.0, cfg.labels.sop_min * 60.0
    test_rows = np.asarray(test_rows, dtype=np.int64)
    breaks = stream_breaks(test_rows, eval_stream["segment_break"])
    test = eval_stream[test_rows]
    test_scores = scores[test_rows]
    smoothed = smooth(test_scores, breaks, cfg.alarms.smooth_windows)
    alarms = raise_alarms(test["t_end"], smoothed, threshold, cfg.refractory_s)
    events = score_events(
        alarms,
        test,
        scored_onsets=[test_onset_s],
        all_onsets=all_onsets,
        sph_s=sph_s,
        sop_s=sop_s,
        hop_s=hop,
    )
    starts, ends = stream_time(test, hop)
    return FoldEval(
        case=case,
        fold=fold,
        scheme=scheme,
        test_block=test_block,
        threshold=float(threshold),
        threshold_source=threshold_source,
        threshold_interictal_h=float(threshold_interictal_h),
        threshold_false_alarms=int(threshold_false_alarms),
        val_interictal_h=float(val_interictal_h),
        events=events,
        test_starts=starts,
        test_ends=ends,
        test_scores=test_scores,
        test_labels=test["label"],
    )


def pool_patient(
    case: str,
    scheme: str,
    folds: Sequence[FoldEval],
    cfg: Config,
    *,
    window_auc: bool = True,
    surrogates: int = 0,
    rng: np.random.Generator | None = None,
) -> PatientResult:
    """Pool one patient's folds of one scheme and compare them with chance.

    ``surrogates > 0`` adds the seizure-time surrogate test, drawing from ``rng``.
    """
    if not folds:
        raise ValueError(f"{case} {scheme}: no folds to pool")
    sph_s, sop_s = cfg.labels.sph_min * 60.0, cfg.labels.sop_min * 60.0
    n_seizures = sum(f.events.n_seizures for f in folds)
    n_predicted = sum(f.events.n_predicted for f in folds)
    false_alarms = sum(f.events.false_alarms for f in folds)
    interictal_h = sum(f.events.interictal_h for f in folds)
    test_h = sum(f.events.test_h for f in folds)
    tiw = min(1.0, sum(f.events.warning_h for f in folds) / test_h) if test_h > 0 else 0.0
    chance = chance_test(n_seizures, n_predicted, tiw, sph_s / 3600.0, sop_s / 3600.0)
    surrogate_p = None
    if surrogates > 0:
        if rng is None:
            raise ValueError("the surrogate test needs a seeded generator")
        streams = [
            SurrogateStream(
                f.events.alarm_times,
                tuple(f.test_starts.tolist()),
                tuple(f.test_ends.tolist()),
                f.events.n_seizures,
            )
            for f in folds
        ]
        surrogate_p = surrogate_test(streams, n_predicted, surrogates, sph_s, sop_s, rng)
    return PatientResult(
        case=case,
        scheme=scheme,
        n_folds=len(folds),
        n_seizures=n_seizures,
        n_predicted=n_predicted,
        sensitivity=n_predicted / n_seizures,
        false_alarms=false_alarms,
        interictal_h=interictal_h,
        fpr_per_h=false_alarms / interictal_h if interictal_h > 0 else math.nan,
        test_h=test_h,
        tiw=tiw,
        chance_sensitivity=chance.chance_sensitivity,
        ioc=chance.ioc,
        p_value=chance.p_value,
        significant=chance.p_value < cfg.evaluation.alpha,
        window_auc=_window_auc(folds) if window_auc else None,
        surrogate_p=surrogate_p,
    )


def summarize(scheme: str, patients: Sequence[PatientResult], alpha: float) -> Summary:
    """Patients above chance and the medians across patients."""
    if not patients:
        raise ValueError(f"no patients to summarise for {scheme}")
    fpr = [p.fpr_per_h for p in patients if not math.isnan(p.fpr_per_h)]
    aucs = [p.window_auc for p in patients if p.window_auc is not None]
    return Summary(
        scheme=scheme,
        n_patients=len(patients),
        n_significant=sum(p.significant for p in patients),
        alpha=alpha,
        median_sensitivity=float(np.median([p.sensitivity for p in patients])),
        median_fpr_per_h=float(np.median(fpr)) if fpr else math.nan,
        median_tiw=float(np.median([p.tiw for p in patients])),
        median_window_auc=float(np.median(aucs)) if aucs else None,
        n_without_interictal=len(patients) - len(fpr),
    )


def _window_auc(folds: Sequence[FoldEval]) -> float | None:
    scores = np.concatenate([f.test_scores for f in folds])
    labels = np.concatenate([f.test_labels for f in folds])
    keep = (labels == PREICTAL) | (labels == INTERICTAL)
    target = labels[keep] == PREICTAL
    if target.all() or not target.any():
        return None
    return float(roc_auc_score(target, scores[keep]))
