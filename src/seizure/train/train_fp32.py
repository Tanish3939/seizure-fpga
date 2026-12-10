"""Per-fold FP32 training and evaluation (SPEC.md, Task 4.3).

``seizure train`` (``make train``) trains the configured variant (``model.variant`` on
``data.channels``) on every fold of every included case:

1. Datasets (Task 4.1): the fold's training windows with augmentation, its validation
   windows without.
2. AdamW with ``train.lr`` and ``train.weight_decay``, batches of ``train.batch_size``,
   cross-entropy, and a ``WeightedRandomSampler`` that draws the classes equally often.
   One epoch draws as many windows as the training set holds (decision D45).
3. Up to ``train.epochs_fp32`` epochs. Training stops when the validation window AUC
   has not improved for ``train.early_stop_patience`` epochs; the best epoch's weights
   are kept.
4. The model scores the rows of the evaluation stream that the Phase 2 harness reads, and
   the harness runs unchanged (:func:`seizure.eval.metrics.evaluate_fold`): threshold on
   the validation stream, or on training-fold interictal scores when that holds too
   little interictal time (Task 2.1), then alarms and events on the test block.
5. Outputs: ``<results>/fp32/<variant>/<case>/fold_<i>/{model.pt, metrics.json,
   scores.npz}`` per trained fold, with ``i`` its test block, and
   ``<results>/fp32/<variant>/results.json`` for the run.

The chronological fold is the last LOSO fold, with the same rows, so it reuses that
fold's model and scores (decision D47). Folds that cannot train are skipped (D28).

Determinism (R12): each fold seeds Python, NumPy and torch from the config seed, the case
and the fold (not the variant) and trains on the CPU with one thread and
``torch.use_deterministic_algorithms(True)``. A fold's results therefore do not depend on
the number of workers or the order they run in. A re-run skips every fold whose outputs
carry the same config hash and git commit.

The log shows validation numbers only. Test results go to the results files, which the
Phase 4 report reads after the variant choice is recorded (Task 4.4).
"""

from __future__ import annotations

import copy
import json
import logging
import random
import time
import zlib
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import WeightedRandomSampler

from seizure.config import Config, config_hash
from seizure.data.build import provenance
from seizure.data.labels import INTERICTAL, PREICTAL
from seizure.eval.alarms import MIN_VAL_INTERICTAL_H, PERCENTILE_STEP
from seizure.eval.metrics import (
    SCHEMES,
    FoldEval,
    SkippedFold,
    evaluate_fold,
    plan_fold,
    pool_patient,
    skip_reason,
    summarize,
)
from seizure.eval.report import NOT_A_DEVICE, write_results
from seizure.models.cnn import (
    SeizureNet1D,
    arch_stats,
    batchnorm_parameters,
    conv_linear_parameters,
)
from seizure.train.dataset import CaseData, WindowDataset

__all__ = [
    "RESULTS_DIR",
    "FitResult",
    "FoldSeeds",
    "FoldTask",
    "TaskResult",
    "TrainError",
    "fit",
    "fold_seeds",
    "plan_tasks",
    "predict",
    "run_dir",
    "run_task",
    "run_train",
    "score_stream",
]

log = logging.getLogger(__name__)

RESULTS_DIR = Path("fp32")
#: Windows per forward pass when scoring; training batches use ``train.batch_size``.
SCORE_CHUNK = 4096
#: Keys that give each use of randomness its own stream from the config seed. The
#: baseline uses 2 (random-score check) and 3 (surrogates).
_FOLD_KEY = 4
_SURROGATE_KEY = 3


class TrainError(RuntimeError):
    """``seizure train`` cannot run, or a fold failed."""


@dataclass(frozen=True)
class FoldTask:
    """One model to train: a fold, plus any fold with the very same rows."""

    case: str
    fold: str  # the fold that trains (a LOSO fold)
    index: int  # its test block; outputs go to fold_<index>
    evaluates: tuple[str, ...]  # every fold scored with this model, ``fold`` first
    n_train: int  # labelled, settled training windows (for scheduling)


@dataclass(frozen=True)
class FoldSeeds:
    python: int
    torch: int
    augment: int
    sampler: int


@dataclass
class FitResult:
    best_epoch: int
    best_val_auc: float
    epochs_run: int
    history: list[dict[str, float]]
    val_scores: np.ndarray = field(repr=False)


@dataclass(frozen=True)
class TaskResult:
    task: FoldTask
    evals: tuple[FoldEval, ...]
    summary: dict[str, Any]  # training summary, as in metrics.json
    resumed: bool


def run_dir(cfg: Config) -> Path:
    """``<results>/fp32/<variant>``: where one run's outputs go."""
    return Path(cfg.paths.results) / RESULTS_DIR / cfg.model.variant


def fold_seeds(cfg: Config, case: str, fold: str) -> FoldSeeds:
    """Seeds of one fold, from the config seed, the case and the fold name (R12)."""
    root = np.random.SeedSequence(
        [cfg.seed, _FOLD_KEY, zlib.crc32(case.encode("utf-8")), zlib.crc32(fold.encode("utf-8"))]
    )
    values = [int(s.generate_state(1, dtype=np.uint64)[0] >> 1) for s in root.spawn(4)]
    return FoldSeeds(*values)


def plan_tasks(data: CaseData, cfg: Config) -> tuple[list[FoldTask], list[SkippedFold]]:
    """The models to train for one case, and the folds that cannot train (D28).

    Folds with identical rows and input shift share one model: the chronological fold
    and the last LOSO fold (D47).
    """
    groups: dict[tuple, list] = {}
    skipped: list[SkippedFold] = []
    for fold in data.folds:
        reason = skip_reason(fold, data.train_windows, data.eval_stream)
        if reason is not None:
            skipped.append(SkippedFold(data.case, fold.name, fold.scheme, reason))
            continue
        key = (
            fold.train_rows,
            fold.val_rows,
            fold.val_stream_rows,
            fold.test_stream_rows,
            fold.test_block,
            data.shifts[fold.name],
        )
        groups.setdefault(key, []).append(fold)
    tasks = []
    for folds in groups.values():
        folds.sort(key=lambda f: (f.scheme != "loso", f.name))
        first = folds[0]
        train = WindowDataset(data.case, first, "train", cfg, data=data)
        tasks.append(
            FoldTask(
                case=data.case,
                fold=first.name,
                index=first.test_block,
                evaluates=tuple(f.name for f in folds),
                n_train=len(train),
            )
        )
    return tasks, skipped


# ------------------------------------------------------------------------ training


def fit(
    model: torch.nn.Module,
    train_ds: WindowDataset,
    val_ds: WindowDataset,
    cfg: Config,
    *,
    sampler_seed: int,
    log_prefix: str = "",
    epochs: int | None = None,
    lr: float | None = None,
    epoch_windows: int | None = None,
) -> FitResult:
    """Train with early stopping on validation window AUC; leave the best weights loaded.

    ``epochs`` and ``lr`` default to ``train.epochs_fp32`` and ``train.lr``; QAT passes
    ``train.epochs_qat`` and ``train.lr_qat`` (Task 5.3). An epoch draws as many windows
    as the training set holds (D45), or ``epoch_windows`` when given (the cross-patient
    base models of Phase 6, D63). Parameters with ``requires_grad`` off stay as they are.
    """
    tc = cfg.train
    max_epochs = tc.epochs_fp32 if epochs is None else epochs
    rate = tc.lr if lr is None else lr
    draws = len(train_ds) if epoch_windows is None else int(epoch_windows)
    if draws < 2:
        raise TrainError(f"{log_prefix}an epoch must draw at least two windows, got {draws}")
    counts = np.bincount(train_ds.labels, minlength=2)
    if counts.min() == 0:
        raise TrainError(f"{log_prefix}training windows hold one class only: {counts.tolist()}")
    target = val_ds.labels == PREICTAL
    if target.all() or not target.any():
        raise TrainError(f"{log_prefix}validation windows hold one class only")
    weights = torch.as_tensor(1.0 / counts[train_ds.labels], dtype=torch.float64)
    sampler = WeightedRandomSampler(
        weights,
        num_samples=draws,
        replacement=True,
        generator=torch.Generator().manual_seed(sampler_seed),
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise TrainError(f"{log_prefix}the model has no trainable parameters")
    optimizer = torch.optim.AdamW(trainable, lr=rate, weight_decay=tc.weight_decay)
    best_auc, best_epoch, best_state = -np.inf, 0, None
    best_scores = np.zeros(0)
    history: list[dict[str, float]] = []
    epoch = 0
    for epoch in range(1, max_epochs + 1):
        began = time.monotonic()
        model.train()
        order = np.fromiter(iter(sampler), dtype=np.int64, count=draws)
        loss_sum, seen = 0.0, 0
        for a in range(0, order.size, tc.batch_size):
            index = order[a : a + tc.batch_size]
            if index.size < 2:
                break  # BatchNorm needs two windows; at most one window is left out
            x, y = train_ds.batch(index)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * index.size
            seen += index.size
        val_scores, val_loss = predict(model, val_ds)
        auc = float(roc_auc_score(target, val_scores))
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss_sum / seen,
                "val_loss": val_loss,
                "val_auc": auc,
                "seconds": time.monotonic() - began,
            }
        )
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch
            best_state = copy.deepcopy(model.state_dict())
            best_scores = val_scores
        elif epoch - best_epoch >= tc.early_stop_patience:
            break
    assert best_state is not None
    model.load_state_dict(best_state)
    return FitResult(best_epoch, best_auc, epoch, history, best_scores)


@torch.no_grad()
def predict(model: torch.nn.Module, ds: WindowDataset) -> tuple[np.ndarray, float]:
    """Scores ``z1 - z0`` of every window of ``ds`` and the mean cross-entropy, in eval mode."""
    model.eval()
    scores = np.empty(len(ds), dtype=np.float64)
    loss_sum = 0.0
    for a in range(0, len(ds), SCORE_CHUNK):
        index = np.arange(a, min(a + SCORE_CHUNK, len(ds)), dtype=np.int64)
        x, y = ds.batch(index)
        z = model(x)
        scores[index] = (z[:, 1] - z[:, 0]).double().numpy()
        loss_sum += float(F.cross_entropy(z, y, reduction="sum"))
    return scores, loss_sum / max(len(ds), 1)


@torch.no_grad()
def score_stream(
    model: SeizureNet1D, data: CaseData, rows: np.ndarray, input_shift: int
) -> np.ndarray:
    """Scores of evaluation-stream ``rows``, every window included, in eval mode."""
    model.eval()
    out = np.empty(rows.size, dtype=np.float64)
    pos = 0
    for part, x in data.x8(data.eval_stream, rows, input_shift, SCORE_CHUNK):
        out[pos : pos + part.size] = model.score(x).double().numpy()
        pos += part.size
    return out


# --------------------------------------------------------------------- one fold


def run_task(task: FoldTask, cfg: Config, out_root: Path) -> TaskResult:
    """Train (or reload) one model, score the stream rows the harness reads, evaluate."""
    began = time.monotonic()
    out = Path(out_root) / task.case / f"fold_{task.index}"
    data = CaseData(task.case, cfg)
    folds = [data.fold(name) for name in task.evaluates]
    onsets = [z.onset_s for z in data.timeline.seizures]
    plans = [plan_fold(task.case, f, data.eval_stream, data.blocks, onsets, cfg) for f in folds]
    meta = provenance(cfg)
    done = _load_done(out, meta)
    if done is not None:
        summary, rows, stream_scores = done
        resumed = True
    else:
        summary, rows, stream_scores = _train_and_score(task, cfg, data, plans, out)
        resumed = False
    scores = np.full(data.eval_stream.size, np.nan)
    scores[rows] = stream_scores
    evals = tuple(evaluate_fold(scores, data.eval_stream, plan, cfg) for plan in plans)
    if not resumed:
        summary["seconds"] = time.monotonic() - began
        metrics = {
            **meta,
            "note": NOT_A_DEVICE,
            **summary,
            "evaluations": [e.to_dict() for e in evals],
        }
        write_results(out / "metrics.json", metrics)
    return TaskResult(task, evals, summary, resumed)


def _train_and_score(
    task: FoldTask, cfg: Config, data: CaseData, plans: Sequence, out: Path
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        seeds = fold_seeds(cfg, task.case, task.fold)
        random.seed(seeds.python)
        np.random.seed(seeds.python % 2**32)  # noqa: NPY002 - seeded for any library use
        torch.manual_seed(seeds.torch)
        fold = data.fold(task.fold)
        shift = data.shifts[fold.name]
        train_ds = WindowDataset(
            task.case,
            fold,
            "train",
            cfg,
            augment=True,
            data=data,
            rng=np.random.default_rng(seeds.augment),
        )
        val_ds = WindowDataset(task.case, fold, "val", cfg, data=data)
        model = SeizureNet1D(cfg.model.variant, cfg.n_channels)
        prefix = f"{task.case} {task.fold}: "
        result = fit(model, train_ds, val_ds, cfg, sampler_seed=seeds.sampler, log_prefix=prefix)
        rows = np.unique(
            np.concatenate([np.concatenate([p.threshold_rows, p.test_rows]) for p in plans])
        )
        stream_scores = score_stream(model, data, rows, shift)
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "variant": cfg.model.variant,
            "n_channels": cfg.n_channels,
            "input_shift": shift,
            "case": task.case,
            "fold": task.fold,
            "best_epoch": result.best_epoch,
        },
        out / "model.pt",
    )
    # The network computes in float32, so its scores are float32 values: storing them as
    # float32 loses nothing and halves the file (the Mac running Phase 4 is short of disk).
    np.savez_compressed(
        out / "scores.npz",
        stream_rows=rows,
        stream_scores=_as_float32(stream_scores),
        val_rows=val_ds.rows,
        val_labels=val_ds.labels.astype(np.int8),
        val_scores=_as_float32(result.val_scores),
    )
    summary = {
        "case": task.case,
        "fold": task.fold,
        "folds": list(task.evaluates),
        "test_block": task.index,
        "variant": cfg.model.variant,
        "n_channels": cfg.n_channels,
        "input_shift": shift,
        "seeds": asdict(seeds),
        "train_windows": _class_counts(train_ds.labels),
        "val_windows": _class_counts(val_ds.labels),
        "epochs_run": result.epochs_run,
        "best_epoch": result.best_epoch,
        "best_val_auc": result.best_val_auc,
        "history": result.history,
        "torch": torch.__version__,
        "device": "cpu",
        "threads": 1,
    }
    return summary, rows, stream_scores


def _as_float32(scores: np.ndarray) -> np.ndarray:
    """``scores`` as float32, checked to be exact."""
    narrow = scores.astype(np.float32)
    if not np.array_equal(narrow.astype(np.float64), scores, equal_nan=True):
        raise TrainError("scores are not float32 values; they cannot be stored as float32")
    return narrow


def _class_counts(labels: np.ndarray) -> dict[str, int]:
    return {
        "preictal": int(np.count_nonzero(labels == PREICTAL)),
        "interictal": int(np.count_nonzero(labels == INTERICTAL)),
    }


def _load_done(
    out: Path, meta: dict[str, Any]
) -> tuple[dict[str, Any], np.ndarray, np.ndarray] | None:
    """The saved summary and stream scores of a fold trained with the same config and code."""
    try:
        metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (
        metrics.get("config_sha256") != meta["config_sha256"]
        or metrics.get("git_commit") != meta["git_commit"]
        or meta["git_commit"] == "unknown"
        or not (out / "model.pt").is_file()
    ):
        return None
    try:
        with np.load(out / "scores.npz", allow_pickle=False) as saved:
            rows, scores = saved["stream_rows"], saved["stream_scores"].astype(np.float64)
    except (OSError, KeyError, ValueError):
        return None
    keys = (
        "case",
        "fold",
        "folds",
        "test_block",
        "variant",
        "n_channels",
        "input_shift",
        "seeds",
        "train_windows",
        "val_windows",
        "epochs_run",
        "best_epoch",
        "best_val_auc",
        "history",
        "torch",
        "device",
        "threads",
        "seconds",
    )
    return {k: metrics[k] for k in keys if k in metrics}, rows, scores


# ------------------------------------------------------------------------- the run


def run_train(cfg: Config, cases: Sequence[str] | None = None, *, jobs: int = 4) -> dict[str, Any]:
    """Train and evaluate every fold of the included cases (or ``cases``); write the run's
    ``results.json`` and return it."""
    processed = Path(cfg.paths.processed)
    try:
        included = json.loads((processed / "cases.json").read_text(encoding="utf-8"))["included"]
    except (OSError, KeyError, ValueError) as exc:
        raise TrainError(
            f"cannot read the included cases from {processed / 'cases.json'} ({exc}); "
            "run `seizure build-data` (make data) first"
        ) from exc
    selected = list(included) if cases is None else sorted(cases)
    outside = sorted(set(selected) - set(included))
    if outside:
        raise TrainError(f"case(s) {outside} are not included; included: {included}")
    if not selected:
        raise TrainError("no included cases to run")

    tasks: list[FoldTask] = []
    skipped: list[SkippedFold] = []
    for case in selected:  # reads every case's cache once up front, so a gap fails fast
        try:
            data = CaseData(case, cfg)
        except Exception as exc:
            raise TrainError(f"{case}: {exc}") from exc
        case_tasks, case_skipped = plan_tasks(data, cfg)
        tasks += case_tasks
        skipped += case_skipped
    for s in skipped:
        log.warning("%s %s: skipped, %s (decision D28)", s.case, s.fold, s.reason)
    out_root = run_dir(cfg)
    log.info(
        "training %s on %d channels: %d models for %d cases with %d worker(s)",
        cfg.model.variant,
        cfg.n_channels,
        len(tasks),
        len(selected),
        jobs,
    )
    done = _run_all(sorted(tasks, key=lambda t: (-t.n_train, t.case, t.fold)), cfg, out_root, jobs)
    results = _assemble(selected, done, skipped, cfg)
    write_results(out_root / "results.json", results)
    v = results["validation"]
    log.info(
        "%s, %d channels: mean validation window AUC %.4f over %d folds",
        cfg.model.variant,
        cfg.n_channels,
        v["mean_auc"],
        v["n_folds"],
    )
    return results


def _run_all(tasks: Sequence[FoldTask], cfg: Config, out_root: Path, jobs: int) -> list[TaskResult]:
    done: list[TaskResult] = []
    failures: list[str] = []
    total = len(tasks)

    def finished(result: TaskResult) -> None:
        done.append(result)
        s = result.summary
        log.info(
            "[%d/%d] %s %s: %s, %d epochs, best %d, validation AUC %.4f, %.0f s",
            len(done),
            total,
            result.task.case,
            result.task.fold,
            "resumed" if result.resumed else "trained",
            s["epochs_run"],
            s["best_epoch"],
            s["best_val_auc"],
            s.get("seconds", float("nan")),
        )

    if jobs <= 1:
        for task in tasks:
            try:
                finished(run_task(task, cfg, out_root))
            except Exception as exc:  # report every failing fold, then stop
                failures.append(f"{task.case} {task.fold}: {type(exc).__name__}: {exc}")
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = {pool.submit(run_task, task, cfg, out_root): task for task in tasks}
            for future in as_completed(futures):
                task = futures[future]
                try:
                    finished(future.result())
                except Exception as exc:  # report every failing fold, then stop
                    failures.append(f"{task.case} {task.fold}: {type(exc).__name__}: {exc}")
    if failures:
        raise TrainError(f"{len(failures)} fold(s) failed:\n  " + "\n  ".join(failures))
    return done


def _assemble(
    cases: Sequence[str], done: Sequence[TaskResult], skipped: Sequence[SkippedFold], cfg: Config
) -> dict[str, Any]:
    alpha = cfg.evaluation.alpha
    order = {case: i for i, case in enumerate(cases)}
    done = sorted(done, key=lambda r: (order[r.task.case], r.task.index))
    folds: list[dict[str, Any]] = []
    evals_by_case: dict[str, list[FoldEval]] = {case: [] for case in cases}
    for r in done:
        s = r.summary
        for e in r.evals:
            evals_by_case[r.task.case].append(e)
            folds.append(
                {
                    **e.to_dict(),
                    "trained_as": r.task.fold,
                    "input_shift": s["input_shift"],
                    "train_preictal": s["train_windows"]["preictal"],
                    "train_interictal": s["train_windows"]["interictal"],
                    "epochs_run": s["epochs_run"],
                    "best_epoch": s["best_epoch"],
                    "val_auc": s["best_val_auc"],
                }
            )
    patients: dict[str, list] = {scheme: [] for scheme in SCHEMES}
    for case in cases:
        evals = evals_by_case[case]
        rng = np.random.default_rng([cfg.seed, _SURROGATE_KEY, zlib.crc32(case.encode("utf-8"))])
        for scheme in SCHEMES:
            own = [e for e in evals if e.scheme == scheme]
            if own:
                patients[scheme].append(
                    pool_patient(
                        case, scheme, own, cfg, surrogates=cfg.evaluation.surrogates, rng=rng
                    )
                )
    trained = [
        {
            "case": r.task.case,
            "fold": r.task.fold,
            "val_auc": r.summary["best_val_auc"],
            "best_epoch": r.summary["best_epoch"],
            "epochs_run": r.summary["epochs_run"],
        }
        for r in done
    ]
    per_patient = {
        case: float(np.mean([t["val_auc"] for t in trained if t["case"] == case]))
        for case in cases
        if any(t["case"] == case for t in trained)
    }
    model = SeizureNet1D(cfg.model.variant, cfg.n_channels)
    arch = arch_stats(cfg.model.variant, cfg.n_channels, cfg.data.window_samples)
    if conv_linear_parameters(model) != arch.parameters:
        raise TrainError("the network's parameter count differs from N9's formulas")
    return {
        **provenance(cfg),
        "note": NOT_A_DEVICE,
        "run": {
            "variant": cfg.model.variant,
            "n_channels": cfg.n_channels,
            "channels": list(cfg.data.channels),
            "config_sha256": config_hash(cfg),
            "arch": arch.as_dict(),
            "batchnorm_parameters": batchnorm_parameters(model),
        },
        "protocol": _protocol(cfg),
        "cases": list(cases),
        "validation": {
            "metric": "window AUC on the fold's validation windows, best epoch",
            "n_folds": len(trained),
            "mean_auc": float(np.mean([t["val_auc"] for t in trained])),
            "per_patient_mean_auc": per_patient,
            "folds": trained,
        },
        "summary": {
            scheme: summarize(scheme, ps, alpha).to_dict() for scheme, ps in patients.items() if ps
        },
        "patients": {scheme: [p.to_dict() for p in ps] for scheme, ps in patients.items()},
        "skipped": [asdict(s) for s in skipped],
        "folds": folds,
    }


def _protocol(cfg: Config) -> dict[str, Any]:
    tc = cfg.train
    return {
        "eval_hop_s": cfg.data.eval_hop_s,
        "train_hop_s": cfg.data.train_hop_s,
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
        "training": {
            "optimizer": tc.optimizer,
            "lr": tc.lr,
            "weight_decay": tc.weight_decay,
            "batch_size": tc.batch_size,
            "max_epochs": tc.epochs_fp32,
            "early_stop_patience": tc.early_stop_patience,
            "early_stop_metric": "validation window AUC",
            "epoch_windows": "as many as the training set holds (decision D45)",
            "class_balance": tc.class_balance,
            "amplitude_scale": list(tc.augment.amplitude_scale),
            "time_shift_samples": tc.augment.time_shift_samples,
            "device": "cpu",
            "threads": 1,
            "deterministic": True,
            "torch": torch.__version__,
        },
    }
