"""QAT, export and the INT8 and INT4 evaluations (SPEC.md, Tasks 5.3, 5.4 and 5.6).

``seizure quant`` (``make quant``) runs QAT twice on every model Phase 4 trained:

- **INT8**, at ``quant.weight_bits`` and ``quant.act_bits`` (8 and 8): the model that
  becomes a profile. After QAT it is exported (Task 5.4) and the golden model
  (:mod:`seizure.golden.cnn_int`) scores every evaluation-stream row the harness reads.
  The harness runs unchanged on those integer scores, so every INT8 number comes from
  the golden model (the Phase 5 principle). The LOSO fold's threshold, rounded down to
  an integer, becomes the profile's ``default_alert_thresh``, and the blob goes to
  ``<results>/profiles/<case>_fold<i>.bin``. The Brevitas model scores the same rows for
  the agreement check.
- **INT4**, with 4-bit weights and activations (Task 5.6): software only. The Brevitas
  model's own scores, exact integers times a power of two, are evaluated.

Per model:

1. Start from the fold's FP32 model, BatchNorm folded (Task 5.1), as a
   :class:`~seizure.models.qcnn.QuantSeizureNet` (Task 5.2). The FP32 model must come
   from the same config (its ``metrics.json`` records the config hash).
2. Calibrate the activation scales on one pass over the fold's training windows, without
   augmentation (decision D53).
3. QAT (Task 5.3): Phase 4's :func:`~seizure.train.train_fp32.fit` with
   ``train.epochs_qat`` epochs at ``train.lr_qat``, so the same class-balanced sampler,
   augmentation, validation window AUC and early stopping, the best epoch kept.
4. Outputs: ``<results>/qat/<variant>/<w8a8|w4a4>/<case>/fold_<i>/{model.pt,
   metrics.json, scores.npz}`` and the run's ``results.json``.

Seeds come from the config seed, the case and the fold, as in Phase 4 but under their
own key, and are the same in both runs, so the runs differ only in bit width. A re-run
skips every fold whose outputs carry the same config hash and git commit (and, for INT8,
whose profile still has the recorded SHA-256).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import re
import time
import zlib
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import brevitas
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from seizure.config import Config, config_hash, config_hashes
from seizure.data.build import provenance
from seizure.data.labels import INTERICTAL, PREICTAL
from seizure.eval.alarms import MIN_VAL_INTERICTAL_H, PERCENTILE_STEP, smooth
from seizure.eval.metrics import (
    SCHEMES,
    FoldEval,
    FoldPlan,
    SkippedFold,
    evaluate_fold,
    plan_fold,
    pool_patient,
    summarize,
)
from seizure.eval.report import NOT_A_DEVICE, write_results
from seizure.golden.blob import Profile, pack, unpack
from seizure.golden.cnn_int import infer_batch
from seizure.golden.filter_coeffs import design_sos, quantize_sos
from seizure.models.cnn import SeizureNet1D, arch_stats
from seizure.models.export import Export, export_profile
from seizure.models.fold_bn import fold as fold_bn
from seizure.models.qcnn import QuantSeizureNet, calibrate, layer_scales
from seizure.train.dataset import CaseData, WindowDataset
from seizure.train.train_fp32 import FoldSeeds, FoldTask, TaskResult, fit, plan_tasks, predict
from seizure.train.train_fp32 import run_dir as fp32_run_dir

__all__ = [
    "INT4_BITS",
    "PROFILES_DIR",
    "RESULTS_DIR",
    "QuantError",
    "alert_threshold",
    "bits_label",
    "int4_config",
    "load_fp32",
    "profile_coeffs",
    "profile_id",
    "profile_path",
    "qat_seeds",
    "run_dir",
    "run_qat",
    "run_quant",
    "run_task",
    "score_rows",
]

log = logging.getLogger(__name__)

RESULTS_DIR = Path("qat")
PROFILES_DIR = Path("profiles")
#: Task 5.6: the INT4 comparison run has 4-bit weights and 4-bit activations.
INT4_BITS = 4
#: Windows per forward pass when scoring a stream.
SCORE_CHUNK = 4096
#: Key of QAT's seeds; Phase 4 uses 4 for training, 3 for surrogates and 2 for the baseline.
_QAT_KEY = 5
_SURROGATE_KEY = 3
_INT32_MIN, _INT32_MAX = -(1 << 31), (1 << 31) - 1
#: Training summary keys that metrics.json keeps and a resumed fold reads back.
_SUMMARY_KEYS = (
    "case",
    "fold",
    "folds",
    "test_block",
    "variant",
    "n_channels",
    "input_shift",
    "weight_bits",
    "act_bits",
    "seeds",
    "fp32_model_sha256",
    "train_windows",
    "val_windows",
    "calibration_batches",
    "calibrated_val_auc",
    "epochs_run",
    "best_epoch",
    "best_val_auc",
    "history",
    "scales_log2",
    "score_scale_log2",
    "export",
    "profile",
    "torch",
    "brevitas",
    "device",
    "threads",
    "seconds",
)


class QuantError(RuntimeError):
    """``seizure quant`` cannot run, or a fold failed."""


# ----------------------------------------------------------------------------- naming


def bits_label(cfg: Config) -> str:
    """``w8a8`` for 8-bit weights and activations, ``w4a4`` for the INT4 run."""
    return f"w{cfg.quant.weight_bits}a{cfg.quant.act_bits}"


def run_dir(cfg: Config) -> Path:
    """``<results>/qat/<variant>/<bits>``: where one QAT run's outputs go."""
    return Path(cfg.paths.results) / RESULTS_DIR / cfg.model.variant / bits_label(cfg)


def profile_path(cfg: Config, case: str, index: int) -> Path:
    """``<results>/profiles/<case>_fold<i>.bin`` (Task 5.4), ``i`` the test block."""
    return Path(cfg.paths.results) / PROFILES_DIR / f"{case}_fold{index}.bin"


def profile_id(case: str, index: int) -> int:
    """Patient number × 1000 + fold (H4's example), the fold being the test block."""
    match = re.fullmatch(r"chb(\d+)", case)
    if match is None:
        raise QuantError(f"cannot form a profile ID for case {case!r}: not a chbNN case")
    if not 0 <= index < 1000:
        raise QuantError(f"{case}: fold {index} does not fit the profile ID's three digits")
    return int(match.group(1)) * 1000 + index


def int4_config(cfg: Config) -> Config:
    """``cfg`` with 4-bit weights and activations: the INT4 run of Task 5.6."""
    quant = cfg.quant.model_copy(update={"weight_bits": INT4_BITS, "act_bits": INT4_BITS})
    return cfg.model_copy(update={"quant": quant})


def _exports_profiles(cfg: Config) -> bool:
    return cfg.quant.weight_bits == 8 and cfg.quant.act_bits == 8


def qat_seeds(cfg: Config, case: str, fold: str) -> FoldSeeds:
    """Seeds of one fold's QAT, from the config seed, the case and the fold (R12)."""
    root = np.random.SeedSequence(
        [cfg.seed, _QAT_KEY, zlib.crc32(case.encode("utf-8")), zlib.crc32(fold.encode("utf-8"))]
    )
    values = [int(s.generate_state(1, dtype=np.uint64)[0] >> 1) for s in root.spawn(4)]
    return FoldSeeds(*values)


def profile_coeffs(cfg: Config) -> np.ndarray:
    """The integer filter coefficients of the config (N3), as the filtered cache used."""
    return quantize_sos(design_sos(cfg), cfg.filter.coef_frac_bits)


def alert_threshold(threshold: float) -> int:
    """The profile's ``default_alert_thresh`` for a harness threshold on integer scores.

    The harness alarms when a smoothed score is above ``threshold``; for an integer score
    ``s``, ``s > threshold`` holds exactly when ``s > floor(threshold)``, so the
    suggestion is ``floor(threshold)``, saturated to int32 (decision D56).
    """
    if not math.isfinite(threshold):
        raise QuantError(f"threshold {threshold} is not finite")
    return int(min(max(math.floor(threshold), _INT32_MIN), _INT32_MAX))


# --------------------------------------------------------------------------- loading


def load_fp32(
    cfg: Config, task: FoldTask, input_shift: int, base_sha: str | Sequence[str]
) -> tuple[SeizureNet1D, str]:
    """The Phase 4 model of ``task`` and its file's SHA-256, checked against the config.

    ``base_sha`` is the hash of the config the FP32 models were trained with, or every
    hash they may have recorded (:func:`~seizure.config.config_hashes`, D63)."""
    accepted = (base_sha,) if isinstance(base_sha, str) else tuple(base_sha)
    folder = fp32_run_dir(cfg) / task.case / f"fold_{task.index}"
    path = folder / "model.pt"
    try:
        raw = path.read_bytes()
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise QuantError(
            f"no FP32 model for {task.case} {task.fold} at {folder} ({exc}); run "
            "`seizure train` (make train) with this config first"
        ) from exc
    if metrics.get("config_sha256") not in accepted:
        raise QuantError(f"{path} was trained with another config than this run's")
    saved = torch.load(path, weights_only=True)
    expected = {
        "variant": cfg.model.variant,
        "n_channels": cfg.n_channels,
        "input_shift": input_shift,
        "case": task.case,
        "fold": task.fold,
    }
    found = {key: saved.get(key) for key in expected}
    if found != expected:
        raise QuantError(f"{path} holds {found}, expected {expected}")
    model = SeizureNet1D(cfg.model.variant, cfg.n_channels)
    model.load_state_dict(saved["state_dict"])
    return model.eval(), hashlib.sha256(raw).hexdigest()


def _calibration_batches(ds: WindowDataset, batch_size: int) -> Iterator[torch.Tensor]:
    """Every window of ``ds`` once, in table order, ``batch_size`` at a time."""
    for a in range(0, len(ds), batch_size):
        yield ds.batch(np.arange(a, min(a + batch_size, len(ds)), dtype=np.int64))[0]


@torch.no_grad()
def score_rows(
    model: QuantSeizureNet,
    data: CaseData,
    rows: np.ndarray,
    input_shift: int,
    score_scale: float,
    profile: Profile | None,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Scores of evaluation-stream ``rows`` in integer units: the golden model's (when a
    profile is given) and the Brevitas model's (``z1 - z0`` over the score scale)."""
    model.eval()
    golden = None if profile is None else np.empty(rows.size, dtype=np.int64)
    brevitas_scores = np.empty(rows.size, dtype=np.float64)
    pos = 0
    for part, x in data.x8(data.eval_stream, rows, input_shift, SCORE_CHUNK):
        z = model(x).double()
        brevitas_scores[pos : pos + part.size] = ((z[:, 1] - z[:, 0]) / score_scale).numpy()
        if golden is not None:
            golden[pos : pos + part.size] = infer_batch(profile, x.numpy().astype(np.int64))[
                "score"
            ]
        pos += part.size
    return golden, brevitas_scores


# --------------------------------------------------------------------- one fold


def run_task(
    task: FoldTask, cfg: Config, out_root: Path, base_sha: str | Sequence[str]
) -> TaskResult:
    """QAT (or reload) one model, score the rows the harness reads, evaluate; for INT8,
    write the profile."""
    began = time.monotonic()
    out = Path(out_root) / task.case / f"fold_{task.index}"
    data = CaseData(task.case, cfg)
    folds = [data.fold(name) for name in task.evaluates]
    onsets = [z.onset_s for z in data.timeline.seizures]
    plans = [plan_fold(task.case, f, data.eval_stream, data.blocks, onsets, cfg) for f in folds]
    meta = provenance(cfg)
    int8 = _exports_profiles(cfg)
    ppath = profile_path(cfg, task.case, task.index) if int8 else None
    done = _load_done(out, meta, ppath)
    exported: Export | None = None
    if done is not None:
        summary, rows, golden, brevitas_scores = done
        resumed = True
    else:
        summary, rows, golden, brevitas_scores, exported = _train_and_score(
            task, cfg, data, plans, out, base_sha
        )
        resumed = False
    stream = brevitas_scores if golden is None else golden.astype(np.float64)
    scores = np.full(data.eval_stream.size, np.nan)
    scores[rows] = stream
    evals = tuple(evaluate_fold(scores, data.eval_stream, plan, cfg) for plan in plans)
    if int8:
        assert golden is not None and ppath is not None
        alert = alert_threshold(evals[0].threshold)
        if exported is not None:
            summary["profile"] = _write_profile(exported.profile, alert, ppath)
        summary["agreement"] = _agreement(
            plans[0], evals[0], rows, golden, brevitas_scores, alert, cfg
        )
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
    task: FoldTask,
    cfg: Config,
    data: CaseData,
    plans: Sequence[FoldPlan],
    out: Path,
    base_sha: str | Sequence[str],
) -> tuple[dict[str, Any], np.ndarray, np.ndarray | None, np.ndarray, Export | None]:
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        seeds = qat_seeds(cfg, task.case, task.fold)
        random.seed(seeds.python)
        np.random.seed(seeds.python % 2**32)  # noqa: NPY002 - seeded for any library use
        torch.manual_seed(seeds.torch)
        fold = data.fold(task.fold)
        shift = data.shifts[fold.name]
        fp32, fp32_sha = load_fp32(cfg, task, shift, base_sha)
        model = QuantSeizureNet(fold_bn(fp32), cfg.quant.weight_bits, cfg.quant.act_bits)
        plain = WindowDataset(task.case, fold, "train", cfg, data=data)
        n_calib = calibrate(model, _calibration_batches(plain, cfg.train.batch_size))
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
        calibrated_scores, _ = predict(model, val_ds)
        calibrated_auc = float(roc_auc_score(val_ds.labels == PREICTAL, calibrated_scores))
        prefix = f"{task.case} {task.fold} {bits_label(cfg)}: "
        result = fit(
            model,
            train_ds,
            val_ds,
            cfg,
            sampler_seed=seeds.sampler,
            log_prefix=prefix,
            epochs=cfg.train.epochs_qat,
            lr=cfg.train.lr_qat,
        )
        model.eval()
        window = cfg.data.window_samples
        scales = layer_scales(model, window)
        rows = np.unique(
            np.concatenate([np.concatenate([p.threshold_rows, p.test_rows]) for p in plans])
        )
        exported = None
        if _exports_profiles(cfg):
            exported = export_profile(
                model,
                profile_id=profile_id(task.case, task.index),
                input_shift=shift,
                filter_coeffs=profile_coeffs(cfg),
                default_alert_thresh=0,
                window=window,
            )
            score_scale = exported.score_scale
        else:
            score_scale = scales["w_fc"] * scales["g"]
        golden, brevitas_scores = score_rows(
            model, data, rows, shift, score_scale, None if exported is None else exported.profile
        )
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
            "weight_bits": cfg.quant.weight_bits,
            "act_bits": cfg.quant.act_bits,
            "case": task.case,
            "fold": task.fold,
            "best_epoch": result.best_epoch,
        },
        out / "model.pt",
    )
    saved: dict[str, np.ndarray] = {
        "stream_rows": rows,
        "brevitas_scores": brevitas_scores,
        "val_rows": val_ds.rows,
        "val_labels": val_ds.labels.astype(np.int8),
        "val_scores": result.val_scores,
    }
    if golden is not None:
        saved["golden_scores"] = _as_int32(golden)
    np.savez_compressed(out / "scores.npz", **saved)
    summary: dict[str, Any] = {
        "case": task.case,
        "fold": task.fold,
        "folds": list(task.evaluates),
        "test_block": task.index,
        "variant": cfg.model.variant,
        "n_channels": cfg.n_channels,
        "input_shift": shift,
        "weight_bits": cfg.quant.weight_bits,
        "act_bits": cfg.quant.act_bits,
        "seeds": asdict(seeds),
        "fp32_model_sha256": fp32_sha,
        "train_windows": _class_counts(train_ds.labels),
        "val_windows": _class_counts(val_ds.labels),
        "calibration_batches": n_calib,
        "calibrated_val_auc": calibrated_auc,
        "epochs_run": result.epochs_run,
        "best_epoch": result.best_epoch,
        "best_val_auc": result.best_val_auc,
        "history": result.history,
        "scales_log2": {k: _log2(v) for k, v in scales.items()},
        "score_scale_log2": _log2(score_scale),
        "torch": torch.__version__,
        "brevitas": brevitas.__version__,
        "device": "cpu",
        "threads": 1,
    }
    if exported is not None:
        p = exported.profile
        summary["export"] = {
            "profile_id": p.profile_id,
            "input_shift": p.input_shift,
            "shifts": list(p.shifts),
            "weights_at_limit": exported.weights_at_limit(),
            "weight_counts": [int(w.size) for w in p.weights],
            "max_abs_bias": [int(np.abs(b).max(initial=0)) for b in p.biases],
        }
    return summary, rows, golden, brevitas_scores, exported


def _write_profile(profile: Profile, alert: int, path: Path) -> dict[str, Any]:
    """Pack the profile with its alert threshold, check it unpacks to itself, write it."""
    final = replace(profile, default_alert_thresh=alert)
    blob = pack(final)
    if unpack(blob) != final:
        raise QuantError(f"{path.name}: the blob does not unpack to the profile it packs")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(blob)
    os.replace(tmp, path)
    return {
        "path": str(path),
        "profile_id": final.profile_id,
        "default_alert_thresh": alert,
        "words": len(blob) // 4,
        "sha256": hashlib.sha256(blob).hexdigest(),
    }


def _agreement(
    plan: FoldPlan,
    ev: FoldEval,
    rows: np.ndarray,
    golden: np.ndarray,
    brevitas_scores: np.ndarray,
    alert: int,
    cfg: Config,
) -> dict[str, int]:
    """How often the Brevitas model and the golden model agree (Task 5.6).

    ``equal_scores`` counts every scored row; the decisions are those of the LOSO fold's
    test windows: the window decision of N6, ``score > default_alert_thresh``, and the
    harness's decision, smoothed score above the fold's threshold.
    """
    pos = np.searchsorted(rows, plan.test_rows)
    if not np.array_equal(rows[pos], plan.test_rows):
        raise QuantError("the scored rows do not cover the test block")
    g = golden[pos].astype(np.float64)
    b = brevitas_scores[pos]
    n = cfg.alarms.smooth_windows
    g_smooth = smooth(g, plan.test_breaks, n)
    b_smooth = smooth(b, plan.test_breaks, n)
    return {
        "scored_windows": int(rows.size),
        "equal_scores": int(np.count_nonzero(brevitas_scores == golden)),
        "test_windows": int(pos.size),
        "window_decisions_agree": int(np.count_nonzero((g > alert) == (b > alert))),
        "smoothed_decisions_agree": int(
            np.count_nonzero((g_smooth > ev.threshold) == (b_smooth > ev.threshold))
        ),
    }


def _as_int32(values: np.ndarray) -> np.ndarray:
    if values.size and (values.min() < _INT32_MIN or values.max() > _INT32_MAX):
        raise QuantError("golden scores leave int32")
    return values.astype(np.int32)


def _log2(value: float) -> int:
    exponent = math.log2(value)
    if not exponent.is_integer():
        raise QuantError(f"scale {value} is not a power of two")
    return int(exponent)


def _class_counts(labels: np.ndarray) -> dict[str, int]:
    return {
        "preictal": int(np.count_nonzero(labels == PREICTAL)),
        "interictal": int(np.count_nonzero(labels == INTERICTAL)),
    }


def _load_done(
    out: Path, meta: dict[str, Any], ppath: Path | None
) -> tuple[dict[str, Any], np.ndarray, np.ndarray | None, np.ndarray] | None:
    """The saved summary and scores of a fold run with the same config and code."""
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
            rows = saved["stream_rows"]
            brevitas_scores = saved["brevitas_scores"]
            golden = saved["golden_scores"].astype(np.int64) if "golden_scores" in saved else None
    except (OSError, KeyError, ValueError):
        return None
    if ppath is not None:
        record = metrics.get("profile") or {}
        try:
            blob = ppath.read_bytes()
        except OSError:
            return None
        if golden is None or hashlib.sha256(blob).hexdigest() != record.get("sha256"):
            return None
    summary = {k: metrics[k] for k in _SUMMARY_KEYS if k in metrics}
    return summary, rows, golden, brevitas_scores


# ------------------------------------------------------------------------- the run


def _included(cfg: Config, cases: Sequence[str] | None) -> list[str]:
    processed = Path(cfg.paths.processed)
    try:
        included = json.loads((processed / "cases.json").read_text(encoding="utf-8"))["included"]
    except (OSError, KeyError, ValueError) as exc:
        raise QuantError(
            f"cannot read the included cases from {processed / 'cases.json'} ({exc}); "
            "run `seizure build-data` (make data) first"
        ) from exc
    selected = list(included) if cases is None else sorted(cases)
    outside = sorted(set(selected) - set(included))
    if outside:
        raise QuantError(f"case(s) {outside} are not included; included: {included}")
    if not selected:
        raise QuantError("no included cases to run")
    return selected


def run_qat(
    cfg: Config,
    cases: Sequence[str] | None = None,
    *,
    jobs: int = 4,
    base: Config | None = None,
) -> dict[str, Any]:
    """One QAT run over every trained fold of the included cases (or ``cases``); writes
    and returns its ``results.json``. ``base`` is the config the FP32 models were trained
    with (default ``cfg``); the INT4 run passes the INT8 run's config."""
    base_cfg = cfg if base is None else base
    base_sha = config_hash(base_cfg)
    accepted = config_hashes(base_cfg)  # FP32 models trained before Phase 6's keys (D63)
    selected = _included(cfg, cases)
    tasks: list[FoldTask] = []
    skipped: list[SkippedFold] = []
    for case in selected:
        try:
            data = CaseData(case, cfg)
        except Exception as exc:
            raise QuantError(f"{case}: {exc}") from exc
        case_tasks, case_skipped = plan_tasks(data, cfg)
        tasks += case_tasks
        skipped += case_skipped
    out_root = run_dir(cfg)
    log.info(
        "QAT %s (%s) on %d channels: %d models for %d cases with %d worker(s)",
        cfg.model.variant,
        bits_label(cfg),
        cfg.n_channels,
        len(tasks),
        len(selected),
        jobs,
    )
    ordered = sorted(tasks, key=lambda t: (-t.n_train, t.case, t.fold))
    done = _run_all(ordered, cfg, out_root, jobs, accepted)
    results = _assemble(selected, done, skipped, cfg, base_sha)
    write_results(out_root / "results.json", results)
    v = results["validation"]
    log.info(
        "%s: mean validation window AUC %.4f over %d folds",
        bits_label(cfg),
        v["mean_auc"],
        v["n_folds"],
    )
    return results


def _run_all(
    tasks: Sequence[FoldTask],
    cfg: Config,
    out_root: Path,
    jobs: int,
    base_sha: str | Sequence[str],
) -> list[TaskResult]:
    done: list[TaskResult] = []
    failures: list[str] = []
    total = len(tasks)

    def finished(result: TaskResult) -> None:
        done.append(result)
        s = result.summary
        log.info(
            "[%d/%d] %s %s %s: %s, %d epochs, best %d, validation AUC %.4f, %.0f s",
            len(done),
            total,
            bits_label(cfg),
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
                finished(run_task(task, cfg, out_root, base_sha))
            except Exception as exc:  # report every failing fold, then stop
                failures.append(f"{task.case} {task.fold}: {type(exc).__name__}: {exc}")
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = {pool.submit(run_task, task, cfg, out_root, base_sha): task for task in tasks}
            for future in as_completed(futures):
                task = futures[future]
                try:
                    finished(future.result())
                except Exception as exc:  # report every failing fold, then stop
                    failures.append(f"{task.case} {task.fold}: {type(exc).__name__}: {exc}")
    if failures:
        raise QuantError(f"{len(failures)} fold(s) failed:\n  " + "\n  ".join(failures))
    return done


def _assemble(
    cases: Sequence[str],
    done: Sequence[TaskResult],
    skipped: Sequence[SkippedFold],
    cfg: Config,
    base_sha: str,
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
            "test_block": r.task.index,
            "val_auc": r.summary["best_val_auc"],
            "best_epoch": r.summary["best_epoch"],
            "epochs_run": r.summary["epochs_run"],
            "calibration_batches": r.summary["calibration_batches"],
            "calibrated_val_auc": r.summary["calibrated_val_auc"],
            "scales_log2": r.summary["scales_log2"],
        }
        for r in done
    ]
    per_patient = {
        case: float(np.mean([t["val_auc"] for t in trained if t["case"] == case]))
        for case in cases
        if any(t["case"] == case for t in trained)
    }
    results: dict[str, Any] = {
        **provenance(cfg),
        "note": NOT_A_DEVICE,
        "run": {
            "variant": cfg.model.variant,
            "n_channels": cfg.n_channels,
            "channels": list(cfg.data.channels),
            "weight_bits": cfg.quant.weight_bits,
            "act_bits": cfg.quant.act_bits,
            "bits": bits_label(cfg),
            "config_sha256": config_hash(cfg),
            "fp32_config_sha256": base_sha,
            "arch": arch_stats(
                cfg.model.variant, cfg.n_channels, cfg.data.window_samples
            ).as_dict(),
            "golden_scores": _exports_profiles(cfg),
        },
        "protocol": _protocol(cfg),
        "cases": list(cases),
        "validation": {
            "metric": "window AUC on the fold's validation windows (Brevitas model), best epoch",
            "n_folds": len(trained),
            "mean_auc": float(np.mean([t["val_auc"] for t in trained])) if trained else None,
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
    if _exports_profiles(cfg):
        exports = [
            {
                "case": r.task.case,
                "fold": r.task.fold,
                "test_block": r.task.index,
                **r.summary["export"],
                **{k: v for k, v in r.summary["profile"].items() if k != "profile_id"},
            }
            for r in done
        ]
        totals = {
            key: int(sum(r.summary["agreement"][key] for r in done))
            for key in (
                "scored_windows",
                "equal_scores",
                "test_windows",
                "window_decisions_agree",
                "smoothed_decisions_agree",
            )
        }
        results["exports"] = exports
        results["agreement"] = {
            **totals,
            "per_fold": [
                {"case": r.task.case, "fold": r.task.fold, **r.summary["agreement"]} for r in done
            ],
        }
    return results


def _protocol(cfg: Config) -> dict[str, Any]:
    tc, q = cfg.train, cfg.quant
    return {
        "eval_hop_s": cfg.data.eval_hop_s,
        "smooth_windows": cfg.alarms.smooth_windows,
        "threshold_mode": cfg.alarms.threshold_mode,
        "target_fpr_per_h": cfg.alarms.target_fpr_per_h,
        "percentile_step": PERCENTILE_STEP,
        "min_val_interictal_h": MIN_VAL_INTERICTAL_H,
        "refractory_s": cfg.refractory_s,
        "sph_min": cfg.labels.sph_min,
        "sop_min": cfg.labels.sop_min,
        "chance_test": cfg.evaluation.chance_test,
        "alpha": cfg.evaluation.alpha,
        "surrogates": cfg.evaluation.surrogates,
        "quantisation": {
            "weight_bits": q.weight_bits,
            "act_bits": q.act_bits,
            "bias_bits": 32,
            "scales": q.scales,
            "granularity": q.granularity,
            "rounding": q.rounding,
            "weights": "per-tensor power-of-two scale from the largest |w|, narrow range",
            "activations": "unsigned, learned per-tensor power-of-two scale, rounded half up",
            "calibration": "one pass over the training windows, unaugmented (D53)",
            "scores": "golden model (INT8)" if _exports_profiles(cfg) else "Brevitas model",
        },
        "training": {
            "start": "folded FP32 model of the same fold (Phase 4)",
            "optimizer": tc.optimizer,
            "lr": tc.lr_qat,
            "weight_decay": tc.weight_decay,
            "batch_size": tc.batch_size,
            "max_epochs": tc.epochs_qat,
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
            "brevitas": brevitas.__version__,
        },
    }


def run_quant(
    cfg: Config, cases: Sequence[str] | None = None, *, jobs: int = 4
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Task 5.3-5.6: the INT8 run (profiles, golden scores), then the INT4 run."""
    if not _exports_profiles(cfg):
        raise QuantError(
            "quant.weight_bits and quant.act_bits must both be 8: the INT8 run gives the "
            "profiles (H4), and the INT4 run is derived from it"
        )
    int8 = run_qat(cfg, cases, jobs=jobs)
    int4 = run_qat(int4_config(cfg), cases, jobs=jobs, base=cfg)
    return int8, int4
