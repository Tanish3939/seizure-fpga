"""The band-power baseline through the full alarm pipeline (SPEC.md, Tasks 2.5 and 2.6).

``seizure baseline`` (``make baseline``) runs every included case:

1. Log band power of every window of both window tables (:mod:`seizure.features.bandpower`).
2. Per fold: standardise the features with the training windows' statistics only (R3),
   fit logistic regression with balanced class weights on the training windows, and
   score every window of the evaluation stream with ``decision_function``. A fold whose
   training windows lack a class cannot train and is skipped (decision D28).
3. Evaluate every fold, pool per patient and summarise across patients
   (:mod:`seizure.eval.metrics`).
4. Random-score check (Task 2.6): the same evaluation with independent N(0, 1) noise as
   every fold's scores, :data:`CALIBRATION_REPEATS` times. Over patients and repetitions,
   the share called above chance must not be significantly above ``evaluation.alpha``.

Outputs: ``<results>/baseline/results.json`` and the Markdown report (default
``reports/phase2_baseline.md``). Randomness comes from the config seed (R12).
"""

from __future__ import annotations

import json
import logging
import zlib
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from seizure.config import Config
from seizure.data.build import provenance
from seizure.data.labels import PREICTAL
from seizure.data.splits import load_folds, rows_from_ranges
from seizure.data.timeline import Timeline
from seizure.data.windows import load_windows
from seizure.eval.alarms import MIN_VAL_INTERICTAL_H, PERCENTILE_STEP
from seizure.eval.metrics import (
    SCHEMES,
    FoldEval,
    FoldPlan,
    PatientResult,
    SkippedFold,
    evaluate_fold,
    plan_fold,
    pool_patient,
    skip_reason,
    summarize,
)
from seizure.eval.report import render_baseline_report, write_report, write_results
from seizure.features.bandpower import BANDS_HZ, POWER_FLOOR, WELCH_NPERSEG, case_features

__all__ = [
    "CALIBRATION_REPEATS",
    "DEFAULT_REPORT",
    "BaselineError",
    "CaseRun",
    "calibration_summary",
    "fit_scores",
    "run_baseline",
    "run_case",
]

log = logging.getLogger(__name__)

#: Task 2.6: the random-score check runs the whole pipeline this many times.
CALIBRATION_REPEATS = 200
#: Logistic regression's iteration limit; the 20 standardised features converge well within it.
MAX_ITER = 1000
DEFAULT_REPORT = Path("reports/phase2_baseline.md")
RESULTS_FILE = Path("baseline") / "results.json"
# Keys that give each use of randomness its own stream from the config seed.
_CALIBRATION_KEY = 2
_SURROGATE_KEY = 3


class BaselineError(RuntimeError):
    """``seizure baseline`` cannot run or a case failed."""


@dataclass(frozen=True)
class CaseRun:
    """Everything one case contributes to the results."""

    case: str
    folds: tuple[FoldEval, ...]
    skipped: tuple[SkippedFold, ...]
    patients: tuple[PatientResult, ...]  # one per scheme the case has folds for
    calibration: dict[str, tuple[bool, ...]]  # scheme -> above chance, per repetition


def fit_scores(
    x_train: np.ndarray, y_train: np.ndarray, x_stream: np.ndarray, seed: int
) -> np.ndarray:
    """Standardise on ``x_train`` only, fit the classifier there and score ``x_stream``."""
    scaler = StandardScaler().fit(x_train)
    model = LogisticRegression(class_weight="balanced", max_iter=MAX_ITER, random_state=seed)
    model.fit(scaler.transform(x_train), y_train)
    return model.decision_function(scaler.transform(x_stream))


def run_case(case: str, cfg: Config, repeats: int = CALIBRATION_REPEATS) -> CaseRun:
    """Train, evaluate and calibrate every fold of one case."""
    processed, interim = Path(cfg.paths.processed), Path(cfg.paths.interim)
    timeline = Timeline.load(interim / case / "timeline.json")
    train, stream = load_windows(processed / case / "windows.npz")
    blocks, folds, _ = load_folds(processed / case / "folds.json")
    onsets = [z.onset_s for z in timeline.seizures]
    x_train, x_stream = case_features(
        train, stream, timeline, interim / case / "raw", cfg.data.window_samples
    )
    plans: list[FoldPlan] = []
    evals: list[FoldEval] = []
    skipped: list[SkippedFold] = []
    for fold in folds:
        reason = skip_reason(fold, train, stream)
        if reason is not None:
            log.warning("%s %s: skipped, %s (decision D28)", case, fold.name, reason)
            skipped.append(SkippedFold(case, fold.name, fold.scheme, reason))
            continue
        plan = plan_fold(case, fold, stream, blocks, onsets, cfg)
        rows = rows_from_ranges(fold.train_rows)
        y = (train["label"][rows] == PREICTAL).astype(np.int64)
        scores = fit_scores(x_train[rows], y, x_stream, cfg.seed)
        evals.append(evaluate_fold(scores, stream, plan, cfg))
        plans.append(plan)
    rng = np.random.default_rng([cfg.seed, _SURROGATE_KEY, _case_key(case)])
    patients = tuple(
        pool_patient(
            case,
            scheme,
            [e for e in evals if e.scheme == scheme],
            cfg,
            surrogates=cfg.evaluation.surrogates,
            rng=rng,
        )
        for scheme in SCHEMES
        if any(e.scheme == scheme for e in evals)
    )
    return CaseRun(
        case=case,
        folds=tuple(evals),
        skipped=tuple(skipped),
        patients=patients,
        calibration=_calibrate(case, stream, plans, cfg, repeats),
    )


def calibration_summary(
    trials: dict[str, list[bool]], alpha: float, repeats: int
) -> dict[str, Any]:
    """Task 2.6's verdict: per scheme, is the share called above chance significantly above
    ``alpha``? One-sided binomial test at level ``alpha`` over patient × repetition trials."""
    out: dict[str, Any] = {"repeats": repeats, "alpha": alpha}
    for scheme, flags in trials.items():
        hits, n = int(sum(flags)), len(flags)
        test = binomtest(hits, n, alpha, alternative="greater")
        # The interval comes from the two-sided test; the one-sided one gives [low, 1].
        interval = binomtest(hits, n, alpha).proportion_ci(confidence_level=0.95, method="exact")
        out[scheme] = {
            "trials": n,
            "significant": hits,
            "fraction": hits / n,
            "ci95": [float(interval.low), float(interval.high)],
            "p_above_alpha": float(test.pvalue),
            "passed": bool(test.pvalue >= alpha),
        }
    out["passed"] = all(out[scheme]["passed"] for scheme in trials)
    return out


def run_baseline(
    cfg: Config,
    cases: Sequence[str] | None = None,
    *,
    jobs: int = 4,
    report_path: Path = DEFAULT_REPORT,
    repeats: int | None = None,
) -> dict[str, Any]:
    """Run the baseline on the included cases (or ``cases``), write the results and report.

    ``repeats`` defaults to :data:`CALIBRATION_REPEATS` random-score repetitions.
    """
    repeats = CALIBRATION_REPEATS if repeats is None else repeats
    processed = Path(cfg.paths.processed)
    try:
        included = json.loads((processed / "cases.json").read_text(encoding="utf-8"))["included"]
    except (OSError, KeyError, ValueError) as exc:
        raise BaselineError(
            f"cannot read the included cases from {processed / 'cases.json'} ({exc}); "
            "run `seizure build-data` (make data) first"
        ) from exc
    selected = list(included) if cases is None else sorted(cases)
    outside = sorted(set(selected) - set(included))
    if outside:
        raise BaselineError(f"case(s) {outside} are not included; included: {included}")
    if not selected:
        raise BaselineError("no included cases to run")

    runs = _run_all(selected, cfg, jobs, repeats)
    results = _assemble(runs, cfg, repeats)
    results_path = Path(cfg.paths.results) / RESULTS_FILE
    write_results(results_path, results)
    write_report(Path(report_path), render_baseline_report(results, str(results_path)))
    return results


def _run_all(cases: Sequence[str], cfg: Config, jobs: int, repeats: int) -> list[CaseRun]:
    done: dict[str, CaseRun] = {}
    failures: list[str] = []
    log.info("baseline on %d case(s) with %d worker(s)", len(cases), jobs)
    if jobs <= 1:
        for case in cases:
            try:
                done[case] = run_case(case, cfg, repeats)
                _log_run(done[case])
            except Exception as exc:  # report every failing case, then stop
                failures.append(f"{case}: {type(exc).__name__}: {exc}")
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = {pool.submit(run_case, case, cfg, repeats): case for case in cases}
            for future in as_completed(futures):
                case = futures[future]
                try:
                    done[case] = future.result()
                    _log_run(done[case])
                except Exception as exc:  # report every failing case, then stop
                    failures.append(f"{case}: {type(exc).__name__}: {exc}")
    if failures:
        raise BaselineError(f"{len(failures)} case(s) failed:\n  " + "\n  ".join(failures))
    return [done[case] for case in cases]


def _assemble(runs: Sequence[CaseRun], cfg: Config, repeats: int) -> dict[str, Any]:
    alpha = cfg.evaluation.alpha
    patients = {s: [p for run in runs for p in run.patients if p.scheme == s] for s in SCHEMES}
    trials = {
        s: [flag for run in runs for flag in run.calibration.get(s, ())]
        for s in SCHEMES
        if any(s in run.calibration for run in runs)
    }
    return {
        **provenance(cfg),
        "note": "Research demonstrator, not a medical device.",
        "protocol": _protocol(cfg, repeats),
        "cases": [run.case for run in runs],
        "summary": {s: summarize(s, ps, alpha).to_dict() for s, ps in patients.items() if ps},
        "patients": {s: [p.to_dict() for p in ps] for s, ps in patients.items()},
        "calibration": calibration_summary(trials, alpha, repeats),
        "skipped": [asdict(s) for run in runs for s in run.skipped],
        "folds": [e.to_dict() for run in runs for e in run.folds],
    }


def _protocol(cfg: Config, repeats: int) -> dict[str, Any]:
    return {
        "eval_hop_s": cfg.data.eval_hop_s,
        "settle_s": cfg.filter.settle_s,
        "smooth_windows": cfg.alarms.smooth_windows,
        "threshold_mode": cfg.alarms.threshold_mode,
        "target_fpr_per_h": cfg.alarms.target_fpr_per_h,
        "percentile_step": PERCENTILE_STEP,
        "min_val_interictal_h": MIN_VAL_INTERICTAL_H,
        "val_tail_fraction": cfg.splits.val_tail_fraction,
        "boundary_buffer_min": cfg.splits.boundary_buffer_min,
        "refractory_s": cfg.refractory_s,
        "sph_min": cfg.labels.sph_min,
        "sop_min": cfg.labels.sop_min,
        "chance_test": cfg.evaluation.chance_test,
        "alpha": cfg.evaluation.alpha,
        "surrogates": cfg.evaluation.surrogates,
        "calibration_repeats": repeats,
        "features": {
            "bands_hz": [list(band) for band in BANDS_HZ],
            "welch_nperseg": WELCH_NPERSEG,
            "power_floor": POWER_FLOOR,
        },
        "model": {
            "kind": "logistic_regression",
            "class_weight": "balanced",
            "max_iter": MAX_ITER,
            "standardised_on": "training windows",
        },
    }


def _calibrate(
    case: str, stream: np.ndarray, plans: Sequence[FoldPlan], cfg: Config, repeats: int
) -> dict[str, tuple[bool, ...]]:
    """Above chance or not, per scheme and repetition, with noise as every fold's scores."""
    rng = np.random.default_rng([cfg.seed, _CALIBRATION_KEY, _case_key(case)])
    schemes = [s for s in SCHEMES if any(p.fold.scheme == s for p in plans)]
    flags: dict[str, list[bool]] = {s: [] for s in schemes}
    for _ in range(repeats):
        evals = [evaluate_fold(rng.standard_normal(stream.size), stream, p, cfg) for p in plans]
        for scheme in schemes:
            own = [e for e in evals if e.scheme == scheme]
            flags[scheme].append(pool_patient(case, scheme, own, cfg, window_auc=False).significant)
    return {s: tuple(v) for s, v in flags.items()}


def _case_key(case: str) -> int:
    return zlib.crc32(case.encode("utf-8"))


def _log_run(run: CaseRun) -> None:
    for patient in run.patients:
        log.info(
            "%s %s: %d/%d seizures predicted, %d false alarms in %.1f interictal h, "
            "TiW %.1f%%, p = %.3g",
            run.case,
            patient.scheme,
            patient.n_predicted,
            patient.n_seizures,
            patient.false_alarms,
            patient.interictal_h,
            100 * patient.tiw,
            patient.p_value,
        )
