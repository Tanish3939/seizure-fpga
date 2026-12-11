"""The personalisation pipeline (SPEC.md, Phase 6): ``seizure personalize``.

For every included patient P, with blocks 0…N-1 (block i holds P's leading seizure i),
the stages adapt a model with more and more of P's own data and are all scored on the
same test blocks: K…N-1, where ``K = max(personalize.ft_after_seizures)`` (2), the
blocks after P's 2nd leading seizure. Everything a stage uses lies before block K.

``base``
    A cross-patient FP32 model, one per subject fold (R6: chb01 and chb21 are held out
    together), trained with Phase 4's recipe on the labelled windows of every other
    included patient, each converted with its own input shift (Task 3.5's rule over all
    of its settled samples). An epoch draws ``personalize.base_epoch_windows`` windows;
    validation is the D26 tail of each training patient, pooled. P has no data in it,
    so its profile uses the training patients' median input shift, activation scales
    from their first ``calib_minutes`` (post-training, power of two) and a threshold
    chosen on their validation streams, all scored as deployed (that shift).
``calibA``
    P's first ``calib_minutes`` of settled recording, unlabelled: the input shift by Task
    3.5's rule on those samples, AdaBN on its first ``adabn_minutes``, re-folding,
    post-training quantisation on the calibration windows (Task 6.1) and the threshold
    from the calibration scores (Task 6.2).
``ftB1``, ``ftB2``
    P's labelled windows of blocks 0…k-1 (k = 1, 2), less any within
    ``splits.boundary_buffer_min`` of block K: ``finetune_layers`` fine-tuned from the
    calibA FP32 model, then a short QAT pass and export (Task 6.3). Early stopping uses
    block k-1 when it holds both classes, otherwise all k blocks. The threshold is chosen
    on block k-1's stream, or on all k blocks' when block k-1 holds under an hour of
    interictal time. A stage whose blocks hold no labelled interictal (or preictal)
    window keeps the previous stage's model and threshold, as a deployed system would
    (decision D62).
``ps``
    The patient-specific reference: Phase 4's recipe and Phase 5's QAT on blocks 0…K-1
    with the D26 validation tail, the input shift by Task 3.5's rule on its training
    windows, the threshold as in Task 2.1. Without interictal training windows it cannot
    train and is reported missing (D62).

Every score comes from the golden integer model (:mod:`seizure.golden.cnn_int`) running
the stage's profile; thresholds are chosen on those integer scores, and the alarm and
event harness of Phase 2 runs unchanged on the test blocks, one block at a time, pooled
per patient. Outputs:

- ``<results>/personalize/base_models/<fold>/{model.pt, profile.bin, metrics.json}``;
- ``<results>/personalize/<case>/<stage>/{profile.bin, metrics.json}`` (Task 6.4);
- ``<results>/personalize/results.json`` for the run.

Seeds come from the config seed, the model's name (fold or case) and the stage, so a
result does not depend on the number of workers. A re-run skips every job whose outputs
carry the same config hash and git commit.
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
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import brevitas
import numpy as np
import torch

from seizure.config import Config, config_hash
from seizure.data.build import provenance
from seizure.data.filtered import (
    INPUT_SHIFT_PERCENTILE,
    abs_histogram,
    coverage,
    hist_percentile,
    percentile_name,
    shift_for_percentile,
    signed_histogram,
)
from seizure.data.labels import INTERICTAL, PREICTAL
from seizure.data.splits import (
    Block,
    Fold,
    cross_patient_folds,
    rows_from_ranges,
    select_windows,
    tail_fold,
    training_stream_rows,
)
from seizure.eval.alarms import (
    MIN_VAL_INTERICTAL_H,
    PERCENTILE_STEP,
    ThresholdChoice,
    interictal_hours,
    search_threshold,
    stream_breaks,
)
from seizure.eval.metrics import (
    FoldEval,
    PatientResult,
    evaluate_test,
    pool_patient,
    summarize,
)
from seizure.eval.report import NOT_A_DEVICE, write_results
from seizure.golden.blob import Profile, pack, unpack
from seizure.golden.cnn_int import infer_batch
from seizure.golden.filter_fixed import to_x8
from seizure.models.cnn import SeizureNet1D
from seizure.models.export import Export, export_profile
from seizure.models.fold_bn import fold as fold_bn
from seizure.models.qcnn import QuantSeizureNet, calibrate
from seizure.personalize.adabn import adabn, ptq_model
from seizure.personalize.finetune import finetune
from seizure.personalize.threshold import threshold_from_calibration
from seizure.train.dataset import CaseData, PooledWindows, RowWindows
from seizure.train.train_fp32 import FitResult, FoldSeeds, fit
from seizure.train.train_qat import alert_threshold, profile_coeffs

__all__ = [
    "BASE_DIR",
    "RESULTS_DIR",
    "BaseTask",
    "PersonalizeError",
    "StagePlan",
    "base_dir",
    "base_tasks",
    "calibration_rows",
    "covered_shift",
    "ft_stage",
    "golden_scores",
    "patient_result",
    "pooled_threshold",
    "profile_id_for",
    "run_base",
    "run_dir",
    "run_patient",
    "run_personalize",
    "run_ps",
    "run_stages",
    "stage_dir",
    "stage_names",
    "stage_seeds",
    "test_block_index",
]

log = logging.getLogger(__name__)

RESULTS_DIR = Path("personalize")
BASE_DIR = "base_models"
RESULTS_FILE = "results.json"
#: Windows per golden-model call when scoring a stream.
SCORE_CHUNK = 4096
#: Stage profiles are numbered patient × 1000 + 100 + the stage's index (Phase 5's fold
#: profiles use patient × 1000 + fold, below 100).
STAGE_ID_OFFSET = 100
#: Key of Phase 6's seeds; Phase 4 uses 4 (and 3 for surrogates, 2 for the baseline),
#: Phase 5 uses 5.
_PERSONALIZE_KEY = 6
_SURROGATE_KEY = 3


class PersonalizeError(RuntimeError):
    """``seizure personalize`` cannot run, or a job failed."""


# ----------------------------------------------------------------------------- naming


def ft_stage(k: int) -> str:
    """The name of the fine-tuning stage after ``k`` labelled seizures: ``ftB1``, ``ftB2``."""
    return f"ftB{k}"


def stage_names(cfg: Config) -> tuple[str, ...]:
    """``base``, ``calibA``, one ``ftB<k>`` per ``personalize.ft_after_seizures``, ``ps``."""
    return ("base", "calibA", *(ft_stage(k) for k in cfg.personalize.ft_after_seizures), "ps")


def test_block_index(cfg: Config) -> int:
    """K: the first test block, the block after the last fine-tuning stage's seizures."""
    return max(cfg.personalize.ft_after_seizures)


def profile_id_for(case: str, stage: str, cfg: Config) -> int:
    """Patient number × 1000 + 100 + the stage's index: chb01's ``calibA`` is 1101."""
    match = re.fullmatch(r"chb(\d+)", case)
    if match is None:
        raise PersonalizeError(f"cannot form a profile ID for case {case!r}: not a chbNN case")
    return int(match.group(1)) * 1000 + STAGE_ID_OFFSET + stage_names(cfg).index(stage)


def run_dir(cfg: Config) -> Path:
    """``<results>/personalize``."""
    return Path(cfg.paths.results) / RESULTS_DIR


def stage_dir(cfg: Config, case: str, stage: str) -> Path:
    """``<results>/personalize/<case>/<stage>`` (Task 6.4)."""
    return run_dir(cfg) / case / stage


def base_dir(cfg: Config, fold: str) -> Path:
    """``<results>/personalize/base_models/<fold>``: one cross-patient base model."""
    return run_dir(cfg) / BASE_DIR / fold


def stage_seeds(cfg: Config, name: str, stage: str) -> FoldSeeds:
    """Seeds of one training job, from the config seed, a model name and a stage (R12)."""
    root = np.random.SeedSequence(
        [
            cfg.seed,
            _PERSONALIZE_KEY,
            zlib.crc32(name.encode("utf-8")),
            zlib.crc32(stage.encode("utf-8")),
        ]
    )
    values = [int(s.generate_state(1, dtype=np.uint64)[0] >> 1) for s in root.spawn(4)]
    return FoldSeeds(*values)


@dataclass(frozen=True)
class BaseTask:
    """One cross-patient base model: a subject fold of :func:`cross_patient_folds`."""

    name: str
    held_out: tuple[str, ...]
    train_cases: tuple[str, ...]
    test_cases: tuple[str, ...]  # held-out cases that are included


def base_tasks(cfg: Config, included: Sequence[str]) -> list[BaseTask]:
    """One base task per subject among the included cases (R6 groups held out together)."""
    return [
        BaseTask(
            name=f["name"],
            held_out=tuple(f["held_out"]),
            train_cases=tuple(f["train_cases"]),
            test_cases=tuple(f["test_cases"]),
        )
        for f in cross_patient_folds(included, cfg.splits.same_subject_groups)
    ]


# ------------------------------------------------------------------------- data helpers


@contextmanager
def _training(seeds: FoldSeeds) -> Iterator[None]:
    """One thread, deterministic algorithms and seeded generators, as in Phases 4 and 5."""
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    random.seed(seeds.python)
    np.random.seed(seeds.python % 2**32)  # noqa: NPY002 - seeded for any library use
    torch.manual_seed(seeds.torch)
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic)


def calibration_rows(eval_stream: np.ndarray, n: int) -> np.ndarray:
    """The first ``n`` settled windows of the evaluation stream, in time order: the start
    of the recording that stage A uses, labelled or not."""
    rows = np.flatnonzero(eval_stream["settled"])[:n]
    if rows.size < n:
        raise PersonalizeError(f"the stream holds {rows.size} settled windows, fewer than {n}")
    return rows


def _window_count(minutes: float, cfg: Config) -> int:
    return round(minutes * 60.0 / cfg.data.eval_hop_s)


def covered_shift(
    data: CaseData, table: np.ndarray, rows: np.ndarray, cfg: Config
) -> tuple[int, float]:
    """Task 3.5's input shift over the samples the windows ``rows`` of ``table`` cover,
    and the 99.9th percentile of |y16| there. A fixed ``quant.input_shift`` wins."""
    rows = np.asarray(rows, dtype=np.int64)
    if rows.size == 0:
        raise PersonalizeError(f"{data.case}: no windows to choose an input shift on")
    hist = np.zeros(1 << 16, dtype=np.int64)
    sel = table[rows]
    for seg in np.unique(sel["seg_idx"]).tolist():
        segment = data.segment(seg)
        mask = coverage(sel["start_sample"][sel["seg_idx"] == seg], data.window, segment.shape[1])
        hist += signed_histogram(np.asarray(segment[:, mask]))
    p = hist_percentile(abs_histogram(hist), INPUT_SHIFT_PERCENTILE)
    fixed = cfg.quant.input_shift
    shift = shift_for_percentile(p) if fixed == "auto" else int(fixed)
    return shift, float(p)


def filter_shift(cfg: Config, case: str) -> tuple[int, float]:
    """Task 3.5's input shift for a training patient of a cross-patient model, from the
    99.9th percentile of |y16| over all its settled samples (``filter/results.json``)."""
    path = Path(cfg.paths.results) / "filter" / "results.json"
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
        p = float(results["cases"][case]["abs_percentiles"][percentile_name()])
    except (OSError, ValueError, KeyError) as exc:
        raise PersonalizeError(
            f"no |y16| percentile for {case} in {path} ({type(exc).__name__}: {exc}); run "
            "`seizure filter-golden` (make filter-golden) with this config first"
        ) from exc
    fixed = cfg.quant.input_shift
    return (shift_for_percentile(p) if fixed == "auto" else int(fixed)), p


class X8Batches(Sequence):
    """Windows of one case as x8 batches for calibration, built when read: the int8
    values are kept, float32 tensors made per batch."""

    def __init__(self, parts: Sequence[np.ndarray]) -> None:
        self.parts = [np.asarray(p, dtype=np.int8) for p in parts if len(p)]

    def __len__(self) -> int:
        return len(self.parts)

    def __getitem__(self, i: int) -> torch.Tensor:  # type: ignore[override]
        return torch.from_numpy(self.parts[i].astype(np.float32))

    @property
    def windows(self) -> int:
        return sum(p.shape[0] for p in self.parts)


def x8_windows(
    data: CaseData, table: np.ndarray, rows: np.ndarray, input_shift: int
) -> list[np.ndarray]:
    """The windows ``rows`` of ``table`` as int8 x8 arrays, :data:`SCORE_CHUNK` at a time."""
    out = []
    for a in range(0, rows.size, SCORE_CHUNK):
        part = rows[a : a + SCORE_CHUNK]
        y16 = data.y16(table["seg_idx"][part], table["start_sample"][part])
        out.append(to_x8(y16, input_shift).astype(np.int8))
    return out


def golden_scores(profile: Profile, data: CaseData, rows: np.ndarray) -> np.ndarray:
    """Golden integer scores (N6) of evaluation-stream ``rows`` under ``profile``, its
    input shift included."""
    rows = np.asarray(rows, dtype=np.int64)
    out = np.empty(rows.size, dtype=np.int64)
    pos = 0
    for x in x8_windows(data, data.eval_stream, rows, profile.input_shift):
        out[pos : pos + x.shape[0]] = infer_batch(profile, x.astype(np.int64))["score"]
        pos += x.shape[0]
    return out


@torch.no_grad()
def _agreement(quant: QuantSeizureNet, export: Export, batches: X8Batches) -> dict[str, int]:
    """How many windows the Brevitas model and the golden model score identically."""
    quant.eval()
    equal = total = 0
    for x in batches:
        z = quant(x).double()
        brevitas_scores = ((z[:, 1] - z[:, 0]) / export.score_scale).numpy()
        golden = infer_batch(export.profile, x.numpy().astype(np.int64))["score"]
        equal += int(np.count_nonzero(brevitas_scores == golden))
        total += int(golden.size)
    return {"windows": total, "equal_scores": equal}


# ------------------------------------------------------------------------- thresholds


def _blocks(first: int, last: int) -> str:
    return f"block {first}" if first == last else f"blocks {first}-{last}"


def _onsets_before(data: CaseData, before_s: float) -> list[float]:
    return [z.onset_s for z in data.timeline.seizures if z.onset_s < before_s]


def labelled_threshold(
    scores: np.ndarray, data: CaseData, rows: np.ndarray, cfg: Config, before_s: float
) -> ThresholdChoice:
    """Task 2.1's threshold on the evaluation-stream ``rows`` of P (time order), whose
    ``scores`` are given; onsets before ``before_s`` may excuse an alarm."""
    es = data.eval_stream
    return search_threshold(
        scores,
        es["label"][rows],
        es["t_end"][rows],
        stream_breaks(rows, es["segment_break"]),
        smooth_windows=cfg.alarms.smooth_windows,
        target_fpr_per_h=cfg.alarms.target_fpr_per_h,
        refractory_s=cfg.refractory_s,
        hop_s=cfg.data.eval_hop_s,
        sph_s=cfg.labels.sph_min * 60.0,
        sop_s=cfg.labels.sop_min * 60.0,
        onsets=_onsets_before(data, before_s),
    )


@dataclass(frozen=True)
class StreamPart:
    """One patient's stream for a pooled threshold: raw scores, labels, window end times,
    smoothing breaks and the seizure onsets that may excuse its alarms."""

    scores: np.ndarray
    labels: np.ndarray
    t_end: np.ndarray
    breaks: np.ndarray
    onsets: tuple[float, ...]


def pooled_threshold(parts: Sequence[StreamPart], cfg: Config) -> ThresholdChoice:
    """Task 2.1's threshold on several patients' streams at once: the lowest candidate
    whose false alarms over all of them are at most the target times their interictal
    hours.

    The streams are laid end to end with gaps longer than a refractory period plus the
    prediction horizon, so no alarm, refractory period or excusing onset reaches from one
    stream into the next, and smoothing restarts at each stream.
    """
    sph_s, sop_s = cfg.labels.sph_min * 60.0, cfg.labels.sop_min * 60.0
    gap = cfg.refractory_s + sph_s + sop_s + cfg.data.eval_hop_s
    scores, labels, t_end, breaks, onsets = [], [], [], [], []
    offset = 0.0
    for part in parts:
        if part.t_end.size == 0:
            continue
        lo, hi = float(part.t_end[0]), float(part.t_end[-1])
        shift = offset - lo
        scores.append(np.asarray(part.scores, dtype=np.float64))
        labels.append(np.asarray(part.labels))
        t_end.append(np.asarray(part.t_end, dtype=np.float64) + shift)
        b = np.asarray(part.breaks, dtype=bool).copy()
        b[0] = True
        breaks.append(b)
        onsets += [o + shift for o in part.onsets if lo + sph_s <= o <= hi + sph_s + sop_s]
        offset = float(t_end[-1][-1]) + gap
    if not scores:
        raise PersonalizeError("no stream to choose a pooled threshold on")
    return search_threshold(
        np.concatenate(scores),
        np.concatenate(labels),
        np.concatenate(t_end),
        np.concatenate(breaks),
        smooth_windows=cfg.alarms.smooth_windows,
        target_fpr_per_h=cfg.alarms.target_fpr_per_h,
        refractory_s=cfg.refractory_s,
        hop_s=cfg.data.eval_hop_s,
        sph_s=sph_s,
        sop_s=sop_s,
        onsets=onsets,
    )


# ------------------------------------------------------------------------ evaluation


def _test_rows(
    data: CaseData, cfg: Config, k: int | None = None, after_s: float = 0.0
) -> list[tuple[Block, np.ndarray]]:
    """Each test block of P (K…N-1) with its settled evaluation-stream rows; ``k`` and
    ``after_s`` (rows starting earlier are left out) are a :class:`StagePlan`'s."""
    k = test_block_index(cfg) if k is None else k
    if len(data.blocks) <= k:
        raise PersonalizeError(
            f"{data.case}: {len(data.blocks)} scorable leading seizures leave no test block "
            f"after seizure {k}"
        )
    es = data.eval_stream
    keep = es["settled"] & (es["t_start"] >= after_s)
    return [(b, np.flatnonzero((es["block_id"] == b.id) & keep)) for b in data.blocks[k:]]


def _evaluate(
    case: str,
    stage: str,
    data: CaseData,
    tests: Sequence[tuple[Block, np.ndarray]],
    test_scores: np.ndarray,
    threshold: float,
    source: str,
    threshold_h: float,
    threshold_alarms: int,
    cfg: Config,
) -> tuple[list[FoldEval], PatientResult]:
    """Alarms and events of every test block at the stage's threshold, pooled for P."""
    scores = np.full(data.eval_stream.size, np.nan)
    scores[np.concatenate([rows for _, rows in tests])] = test_scores
    onsets = tuple(z.onset_s for z in data.timeline.seizures)
    evals = [
        evaluate_test(
            scores,
            data.eval_stream,
            rows,
            cfg,
            threshold=threshold,
            case=case,
            fold=f"block_{block.id:02d}",
            scheme=stage,
            test_block=block.id,
            test_onset_s=block.onset_s,
            all_onsets=onsets,
            threshold_source=source,
            threshold_interictal_h=threshold_h,
            threshold_false_alarms=threshold_alarms,
            val_interictal_h=threshold_h,
        )
        for block, rows in tests
    ]
    rng = np.random.default_rng([cfg.seed, _SURROGATE_KEY, zlib.crc32(case.encode("utf-8"))])
    patient = pool_patient(case, stage, evals, cfg, surrogates=cfg.evaluation.surrogates, rng=rng)
    return evals, patient


# --------------------------------------------------------------------------- outputs


def _write_profile(profile: Profile, path: Path) -> dict[str, Any]:
    """Pack ``profile``, check it unpacks to itself, write it; what metrics.json records."""
    blob = pack(profile)
    if unpack(blob) != profile:
        raise PersonalizeError(f"{path}: the blob does not unpack to the profile it packs")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(blob)
    os.replace(tmp, path)
    return {
        "path": str(path),
        "profile_id": profile.profile_id,
        "input_shift": profile.input_shift,
        "shifts": list(profile.shifts),
        "default_alert_thresh": profile.default_alert_thresh,
        "words": len(blob) // 4,
        "sha256": hashlib.sha256(blob).hexdigest(),
    }


def _load_done(out: Path, meta: dict[str, Any], *, profile: bool = True) -> dict[str, Any] | None:
    """The saved metrics of a job made with the same config and code, its profile intact."""
    try:
        metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (
        metrics.get("config_sha256") != meta["config_sha256"]
        or metrics.get("git_commit") != meta["git_commit"]
        or meta["git_commit"] == "unknown"
    ):
        return None
    if metrics.get("missing") or not profile:
        return metrics
    try:
        blob = (out / "profile.bin").read_bytes()
    except OSError:
        return None
    if hashlib.sha256(blob).hexdigest() != metrics.get("profile", {}).get("sha256"):
        return None
    return metrics


def _stage_metrics(
    meta: dict[str, Any],
    case: str,
    stage: str,
    profile_info: dict[str, Any],
    threshold: dict[str, Any],
    evals: Sequence[FoldEval],
    patient: PatientResult,
    **extra: Any,
) -> dict[str, Any]:
    return {
        **meta,
        "note": NOT_A_DEVICE,
        "case": case,
        "stage": stage,
        "missing": None,
        **extra,
        "threshold": threshold,
        "profile": profile_info,
        "evaluations": [e.to_dict() for e in evals],
        "patient": patient.to_dict(),
    }


def _fit_summary(result: FitResult) -> dict[str, Any]:
    return {
        "epochs_run": result.epochs_run,
        "best_epoch": result.best_epoch,
        "best_val_auc": result.best_val_auc,
        "history": result.history,
    }


def _class_counts(labels: np.ndarray) -> dict[str, int]:
    return {
        "preictal": int(np.count_nonzero(labels == PREICTAL)),
        "interictal": int(np.count_nonzero(labels == INTERICTAL)),
    }


def _log2(value: float) -> int:
    exponent = int(round(np.log2(value)))
    if 2.0**exponent != value:
        raise PersonalizeError(f"scale {value} is not a power of two")
    return exponent


def _export_summary(export: Export) -> dict[str, Any]:
    p = export.profile
    return {
        "input_shift": p.input_shift,
        "shifts": list(p.shifts),
        "scales_log2": {k: _log2(v) for k, v in export.scales.items()},
        "score_scale_log2": _log2(export.score_scale),
        "weights_at_limit": export.weights_at_limit(),
    }


# ------------------------------------------------------------------------ base models


def run_base(task: BaseTask, cfg: Config, out: Path | None = None) -> dict[str, Any]:
    """Train (or reload) one cross-patient base model; export its profile template and
    choose its threshold on the training patients' validation streams. It is saved in
    ``out``, by default :func:`base_dir` (the external test keeps its own, Task 10.4)."""
    began = time.monotonic()
    out = base_dir(cfg, task.name) if out is None else Path(out)
    meta = provenance(cfg)
    done = _load_done(out, meta)
    if done is not None and (out / "model.pt").is_file():
        done["resumed"] = True
        return done
    seeds = stage_seeds(cfg, task.name, "base")
    with _training(seeds):
        datas = {c: CaseData(c, cfg) for c in task.train_cases}
        shifts = {c: filter_shift(cfg, c) for c in task.train_cases}
        buffer_s = cfg.splits.boundary_buffer_min * 60.0
        tails: dict[str, Fold] = {}
        train_parts, val_parts = [], []
        for i, (case, data) in enumerate(datas.items()):
            tail = tail_fold(
                f"{case}_all",
                "all",
                data.train_windows,
                data.eval_stream,
                data.blocks,
                train_blocks=[b.id for b in data.blocks],
                test=None,
                buffer_s=buffer_s,
                val_fraction=cfg.splits.val_tail_fraction,
                window_samples=cfg.data.window_samples,
            )
            tails[case] = tail
            shift = shifts[case][0]
            rng = np.random.default_rng([seeds.augment, i])
            train_parts.append(
                RowWindows(
                    data,
                    data.train_windows,
                    rows_from_ranges(tail.train_rows),
                    shift,
                    cfg,
                    augment=True,
                    rng=rng,
                )
            )
            val_parts.append(
                RowWindows(data, data.train_windows, rows_from_ranges(tail.val_rows), shift, cfg)
            )
        train_ds, val_ds = PooledWindows(train_parts), PooledWindows(val_parts)
        model = SeizureNet1D(cfg.model.variant, cfg.n_channels)
        result = fit(
            model,
            train_ds,
            val_ds,
            cfg,
            sampler_seed=seeds.sampler,
            log_prefix=f"{task.name} base: ",
            epoch_windows=cfg.personalize.base_epoch_windows,
        )
        model.eval()

        # P has nothing in the base profile: the training patients' median input shift,
        # their calibration windows and their validation streams, scored as deployed.
        ordered = sorted(s for s, _ in shifts.values())
        population_shift = ordered[(len(ordered) - 1) // 2]
        n_calib = _window_count(cfg.personalize.calib_minutes, cfg)
        calib = X8Batches(
            [
                x
                for case, data in datas.items()
                for x in x8_windows(
                    data,
                    data.eval_stream,
                    calibration_rows(data.eval_stream, n_calib),
                    population_shift,
                )
            ]
        )
        quant = ptq_model(model, calib)
        export = export_profile(
            quant,
            profile_id=0,
            input_shift=population_shift,
            filter_coeffs=profile_coeffs(cfg),
            default_alert_thresh=0,
            window=cfg.data.window_samples,
        )
        agreement = _agreement(quant, export, calib)
        parts, stream_h = [], {}
        for case, data in datas.items():
            rows = rows_from_ranges(tails[case].val_stream_rows)
            es = data.eval_stream
            parts.append(
                StreamPart(
                    golden_scores(export.profile, data, rows).astype(np.float64),
                    es["label"][rows],
                    es["t_end"][rows],
                    stream_breaks(rows, es["segment_break"]),
                    tuple(z.onset_s for z in data.timeline.seizures),
                )
            )
            stream_h[case] = interictal_hours(es["label"][rows], cfg.data.eval_hop_s)
        choice = pooled_threshold(parts, cfg)
    profile = replace(export.profile, default_alert_thresh=alert_threshold(choice.threshold))
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "variant": cfg.model.variant,
            "n_channels": cfg.n_channels,
            "fold": task.name,
            "train_cases": list(task.train_cases),
            "best_epoch": result.best_epoch,
        },
        out / "model.pt",
    )
    metrics = {
        **meta,
        "note": NOT_A_DEVICE,
        "fold": task.name,
        "held_out": list(task.held_out),
        "train_cases": list(task.train_cases),
        "seeds": asdict(seeds),
        "input_shifts": {c: {"shift": s, "p999": p} for c, (s, p) in shifts.items()},
        "population_input_shift": population_shift,
        "train_windows": _class_counts(train_ds.labels),
        "val_windows": _class_counts(val_ds.labels),
        "epoch_windows": cfg.personalize.base_epoch_windows,
        **_fit_summary(result),
        "calibration_windows": calib.windows,
        "export": _export_summary(export),
        "agreement": agreement,
        "threshold": {
            "value": choice.threshold,
            "source": "training patients' validation streams",
            "interictal_h": choice.interictal_h,
            "false_alarms": choice.false_alarms,
            "per_case_interictal_h": stream_h,
        },
        "profile": _write_profile(profile, out / "profile.bin"),
        "torch": torch.__version__,
        "brevitas": brevitas.__version__,
        "threads": 1,
        "seconds": time.monotonic() - began,
    }
    write_results(out / "metrics.json", metrics)
    return metrics


def _load_base(
    cfg: Config, task_name: str, out: Path | None = None
) -> tuple[SeizureNet1D, Profile, dict[str, Any]]:
    out = base_dir(cfg, task_name) if out is None else Path(out)
    meta = provenance(cfg)
    metrics = _load_done(out, meta)
    if metrics is None:
        raise PersonalizeError(f"no base model of this config and commit at {out}")
    saved = torch.load(out / "model.pt", weights_only=True)
    model = SeizureNet1D(saved["variant"], saved["n_channels"])
    model.load_state_dict(saved["state_dict"])
    profile = unpack((out / "profile.bin").read_bytes())
    return model.eval(), profile, metrics


# ------------------------------------------------------------- one patient: base, A, B


@dataclass(frozen=True)
class StagePlan:
    """What :func:`run_stages` does for one patient: Phase 6's plan (:func:`run_patient`)
    or the external test's (Task 10.4)."""

    ft_after: tuple[int, ...]  # one fine-tuning stage ftB<k> per k
    test_k: int  # the first test block
    out_dir: Path  # each stage writes <out_dir>/<stage>/{profile.bin, metrics.json}
    profile_ids: dict[str, int]  # by stage
    base_name: str
    test_after_s: float = 0.0  # test windows must also start at or after this time

    @property
    def stages(self) -> tuple[str, ...]:
        return ("base", "calibA", *(ft_stage(k) for k in self.ft_after))


@dataclass
class _Stage:
    """A finished stage, for the next one to carry forward."""

    name: str
    profile: Profile
    threshold: dict[str, Any]
    test_scores: np.ndarray


def run_patient(case: str, base_name: str, cfg: Config) -> list[dict[str, Any]]:
    """Stages ``base``, ``calibA`` and ``ftB<k>`` of one patient; their metrics."""
    names = [s for s in stage_names(cfg) if s != "ps"]
    meta = provenance(cfg)
    done = [_load_done(stage_dir(cfg, case, s), meta) for s in names]
    if all(d is not None for d in done):
        return [{**d, "resumed": True} for d in done if d is not None]
    plan = StagePlan(
        ft_after=tuple(cfg.personalize.ft_after_seizures),
        test_k=test_block_index(cfg),
        out_dir=run_dir(cfg) / case,
        profile_ids={s: profile_id_for(case, s, cfg) for s in names},
        base_name=base_name,
    )
    return run_stages(case, CaseData(case, cfg), _load_base(cfg, base_name), plan, cfg)


def run_stages(
    case: str,
    data: CaseData,
    base: tuple[SeizureNet1D, Profile, dict[str, Any]],
    plan: StagePlan,
    cfg: Config,
) -> list[dict[str, Any]]:
    """The stages of ``plan`` on one patient's ``data``, starting from ``base`` (a model,
    its profile and metrics, as :func:`run_base` saves them); their metrics."""
    meta = provenance(cfg)
    began = time.monotonic()
    tests = _test_rows(data, cfg, plan.test_k, plan.test_after_s)
    test_rows = np.concatenate([rows for _, rows in tests])
    first_test = data.blocks[plan.test_k]
    test_start_s = max(first_test.start_s, plan.test_after_s)
    buffer_s = cfg.splits.boundary_buffer_min * 60.0
    coeffs = profile_coeffs(cfg)
    es = data.eval_stream
    out: list[dict[str, Any]] = []

    def finish(
        stage: str,
        profile: Profile,
        threshold: dict[str, Any],
        test_scores: np.ndarray,
        **extra: Any,
    ) -> _Stage:
        final = replace(
            profile,
            profile_id=plan.profile_ids[stage],
            default_alert_thresh=alert_threshold(threshold["value"]),
        )
        evals, patient = _evaluate(
            case,
            stage,
            data,
            tests,
            test_scores,
            threshold["value"],
            threshold["source"],
            float(threshold.get("interictal_h", threshold.get("hours", 0.0))),
            int(threshold.get("false_alarms", threshold.get("alarms", 0))),
            cfg,
        )
        folder = plan.out_dir / stage
        info = _write_profile(final, folder / "profile.bin")
        metrics = _stage_metrics(meta, case, stage, info, threshold, evals, patient, **extra)
        write_results(folder / "metrics.json", metrics)
        out.append(metrics)
        return _Stage(stage, final, threshold, test_scores)

    # Base: nothing from P.
    base_model, base_profile, base_metrics = base
    previous = finish(
        "base",
        base_profile,
        dict(base_metrics["threshold"]),
        golden_scores(base_profile, data, test_rows),
        base_model=plan.base_name,
        input_shift={"value": base_profile.input_shift, "source": "training patients' median"},
    )

    # Stage A: the first calib_minutes of settled recording, unlabelled.
    seeds = stage_seeds(cfg, case, "calibA")
    with _training(seeds):
        calib_rows = calibration_rows(es, _window_count(cfg.personalize.calib_minutes, cfg))
        if es["t_end"][calib_rows[-1]] > test_start_s - buffer_s:
            raise PersonalizeError(
                f"{case}: the calibration period ends at {es['t_end'][calib_rows[-1]]:.0f} s, "
                f"inside the buffer before the first test window ({test_start_s:.0f} s)"
            )
        shift_a, p999 = covered_shift(data, es, calib_rows, cfg)
        calib = X8Batches(x8_windows(data, es, calib_rows, shift_a))
        n_adabn = _window_count(cfg.personalize.adabn_minutes, cfg)
        if cfg.personalize.adabn:
            adabn_x = torch.from_numpy(
                np.concatenate(x8_windows(data, es, calib_rows[:n_adabn], shift_a)).astype(
                    np.float32
                )
            )
            model_a = adabn(base_model, adabn_x)
        else:
            model_a = base_model
        quant_a = ptq_model(model_a, calib)
        export_a = export_profile(
            quant_a,
            profile_id=plan.profile_ids["calibA"],
            input_shift=shift_a,
            filter_coeffs=coeffs,
            default_alert_thresh=0,
            window=cfg.data.window_samples,
        )
        agreement_a = _agreement(quant_a, export_a, calib)
        calib_scores = golden_scores(export_a.profile, data, calib_rows)
        chosen = threshold_from_calibration(
            calib_scores.astype(np.float64),
            cfg.alarms.target_fpr_per_h,
            cfg.refractory_s,
            t_end=es["t_end"][calib_rows],
            breaks=stream_breaks(calib_rows, es["segment_break"]),
            smooth_windows=cfg.alarms.smooth_windows,
            hop_s=cfg.data.eval_hop_s,
        )
    previous = finish(
        "calibA",
        export_a.profile,
        {"value": chosen.threshold, "source": f"calibration ({chosen.method})", **chosen.to_dict()},
        golden_scores(export_a.profile, data, test_rows),
        input_shift={"value": shift_a, "source": "calibration samples", "p999": p999},
        calibration={
            "windows": int(calib_rows.size),
            "adabn_windows": n_adabn if cfg.personalize.adabn else 0,
            "start_s": float(es["t_start"][calib_rows[0]]),
            "end_s": float(es["t_end"][calib_rows[-1]]),
        },
        export=_export_summary(export_a),
        agreement=agreement_a,
    )

    # Stages B: fine-tuning on the labelled blocks 0…k-1.
    tw = data.train_windows
    for k in plan.ft_after:
        stage = ft_stage(k)
        rows = np.flatnonzero(
            select_windows(tw, range(k), first_test, buffer_s) & (tw["label"] >= 0)
        )
        counts = _class_counts(tw["label"][rows])
        if min(counts.values()) == 0:
            missing = [c for c, n in counts.items() if n == 0]
            log.warning(
                "%s %s: %s hold(s) no labelled %s windows; the stage keeps %s (D62)",
                case,
                stage,
                _blocks(0, k - 1),
                " or ".join(missing),
                previous.name,
            )
            previous = finish(
                stage,
                previous.profile,
                previous.threshold,
                previous.test_scores,
                carried_from=previous.name,
                carried_because=(
                    f"no labelled {' or '.join(missing)} windows in {_blocks(0, k - 1)}"
                ),
                train_windows=counts,
            )
            continue
        latest = rows[tw["block_id"][rows] == k - 1]
        latest_counts = _class_counts(tw["label"][latest])
        if min(latest_counts.values()) > 0 or k == 1:
            es_rows, es_source = latest, _blocks(k - 1, k - 1)
        else:
            es_rows, es_source = (
                rows,
                f"{_blocks(0, k - 1)} ({_blocks(k - 1, k - 1)} holds one class)",
            )
        seeds = stage_seeds(cfg, case, stage)
        with _training(seeds):
            train_ds = RowWindows(
                data, tw, rows, shift_a, cfg, augment=True, rng=np.random.default_rng(seeds.augment)
            )
            val_ds = RowWindows(data, tw, es_rows, shift_a, cfg)
            tuned = finetune(
                model_a,
                train_ds,
                val_ds,
                calib,
                cfg,
                seeds=seeds,
                qat_seeds=stage_seeds(cfg, case, stage + "/qat"),
                profile_id=plan.profile_ids[stage],
                input_shift=shift_a,
                filter_coeffs=coeffs,
                log_prefix=f"{case} {stage}: ",
            )
            agreement = _agreement(tuned.quant, tuned.export, calib)
        threshold_rows = np.flatnonzero(select_windows(es, (k - 1,), first_test, buffer_s))
        source = _blocks(k - 1, k - 1)
        short = interictal_hours(es["label"][threshold_rows], cfg.data.eval_hop_s)
        if short < MIN_VAL_INTERICTAL_H and k > 1:
            threshold_rows = np.flatnonzero(select_windows(es, range(k), first_test, buffer_s))
            source = _blocks(0, k - 1)
        profile = tuned.export.profile
        choice = labelled_threshold(
            golden_scores(profile, data, threshold_rows).astype(np.float64),
            data,
            threshold_rows,
            cfg,
            first_test.start_s,
        )
        previous = finish(
            stage,
            profile,
            {
                "value": choice.threshold,
                "source": source,
                "interictal_h": choice.interictal_h,
                "false_alarms": choice.false_alarms,
            },
            golden_scores(profile, data, test_rows),
            carried_from=None,
            input_shift={"value": shift_a, "source": "calibA"},
            train_windows=counts,
            early_stopping={"source": es_source, "windows": _class_counts(val_ds.labels)},
            finetune=tuned.summary(),
            export=_export_summary(tuned.export),
            agreement=agreement,
        )
    log.info("%s: base, calibA and fine-tuning stages in %.0f s", case, time.monotonic() - began)
    return out


# ------------------------------------------------------------ one patient: reference


def run_ps(case: str, cfg: Config) -> dict[str, Any]:
    """The patient-specific reference ``ps``: Phase 4 and Phase 5 on blocks 0…K-1."""
    folder = stage_dir(cfg, case, "ps")
    meta = provenance(cfg)
    done = _load_done(folder, meta)
    if done is not None:
        return {**done, "resumed": True}
    began = time.monotonic()
    data = CaseData(case, cfg)
    tests = _test_rows(data, cfg)
    k_test = test_block_index(cfg)
    first_test = data.blocks[k_test]
    buffer_s = cfg.splits.boundary_buffer_min * 60.0
    fold = tail_fold(
        "ps",
        "ps",
        data.train_windows,
        data.eval_stream,
        data.blocks,
        train_blocks=range(k_test),
        test=k_test,
        buffer_s=buffer_s,
        val_fraction=cfg.splits.val_tail_fraction,
        window_samples=cfg.data.window_samples,
    )
    tw, es = data.train_windows, data.eval_stream
    train_rows = rows_from_ranges(fold.train_rows)
    train_rows = train_rows[(tw["label"][train_rows] >= 0) & tw["settled"][train_rows]]
    val_rows = rows_from_ranges(fold.val_rows)
    val_rows = val_rows[(tw["label"][val_rows] >= 0) & tw["settled"][val_rows]]
    counts, val_counts = (
        _class_counts(tw["label"][train_rows]),
        _class_counts(tw["label"][val_rows]),
    )
    if min(counts.values()) == 0 or min(val_counts.values()) == 0:
        lacking = [f"training {c}" for c, n in counts.items() if n == 0]
        lacking += [f"validation {c}" for c, n in val_counts.items() if n == 0]
        reason = f"no {' or '.join(lacking)} windows in {_blocks(0, k_test - 1)}"
        log.warning("%s ps: %s; the reference is missing (D62)", case, reason)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "profile.bin").unlink(missing_ok=True)
        metrics = {
            **meta,
            "note": NOT_A_DEVICE,
            "case": case,
            "stage": "ps",
            "missing": reason,
            "train_windows": counts,
            "val_windows": val_counts,
        }
        write_results(folder / "metrics.json", metrics)
        return metrics

    seeds = stage_seeds(cfg, case, "ps")
    with _training(seeds):
        shift, p999 = covered_shift(data, tw, train_rows, cfg)
        train_ds = RowWindows(
            data, tw, train_rows, shift, cfg, augment=True, rng=np.random.default_rng(seeds.augment)
        )
        val_ds = RowWindows(data, tw, val_rows, shift, cfg)
        model = SeizureNet1D(cfg.model.variant, cfg.n_channels)
        fp32 = fit(
            model, train_ds, val_ds, cfg, sampler_seed=seeds.sampler, log_prefix=f"{case} ps: "
        )
        model.eval()
        qat_seeds = stage_seeds(cfg, case, "ps/qat")
        torch.manual_seed(qat_seeds.torch)
        quant = QuantSeizureNet(fold_bn(model), cfg.quant.weight_bits, cfg.quant.act_bits)
        plain = RowWindows(data, tw, train_rows, shift, cfg)
        n_calib = calibrate(
            quant,
            (
                plain.batch(np.arange(a, min(a + cfg.train.batch_size, len(plain))))[0]
                for a in range(0, len(plain), cfg.train.batch_size)
            ),
        )
        qat = fit(
            quant,
            RowWindows(
                data,
                tw,
                train_rows,
                shift,
                cfg,
                augment=True,
                rng=np.random.default_rng(qat_seeds.augment),
            ),
            val_ds,
            cfg,
            sampler_seed=qat_seeds.sampler,
            log_prefix=f"{case} ps QAT: ",
            epochs=cfg.train.epochs_qat,
            lr=cfg.train.lr_qat,
        )
        quant.eval()
        export = export_profile(
            quant,
            profile_id=profile_id_for(case, "ps", cfg),
            input_shift=shift,
            filter_coeffs=profile_coeffs(cfg),
            default_alert_thresh=0,
            window=cfg.data.window_samples,
        )
        calib_rows = calibration_rows(es, _window_count(cfg.personalize.calib_minutes, cfg))
        agreement = _agreement(quant, export, X8Batches(x8_windows(data, es, calib_rows, shift)))

    # Task 2.1: the validation stream, or training interictal when it holds under an hour.
    threshold_rows = rows_from_ranges(fold.val_stream_rows)
    val_h = interictal_hours(es["label"][threshold_rows], cfg.data.eval_hop_s)
    source = "validation"
    if val_h < MIN_VAL_INTERICTAL_H:
        pool = training_stream_rows(fold, es, data.blocks, buffer_s)
        threshold_rows = pool[es["label"][pool] == INTERICTAL]
        source = "training"
    profile = export.profile
    choice = labelled_threshold(
        golden_scores(profile, data, threshold_rows).astype(np.float64),
        data,
        threshold_rows,
        cfg,
        first_test.start_s,
    )
    test_rows = np.concatenate([rows for _, rows in tests])
    evals, patient = _evaluate(
        case,
        "ps",
        data,
        tests,
        golden_scores(profile, data, test_rows),
        choice.threshold,
        source,
        choice.interictal_h,
        choice.false_alarms,
        cfg,
    )
    final = replace(profile, default_alert_thresh=alert_threshold(choice.threshold))
    info = _write_profile(final, folder / "profile.bin")
    metrics = _stage_metrics(
        meta,
        case,
        "ps",
        info,
        {
            "value": choice.threshold,
            "source": source,
            "interictal_h": choice.interictal_h,
            "false_alarms": choice.false_alarms,
            "val_interictal_h": val_h,
        },
        evals,
        patient,
        seeds=asdict(seeds),
        input_shift={"value": shift, "source": "training windows", "p999": p999},
        train_windows=counts,
        val_windows=val_counts,
        fp32=_fit_summary(fp32),
        qat={"calibration_batches": n_calib, **_fit_summary(qat)},
        export=_export_summary(export),
        agreement=agreement,
        seconds=time.monotonic() - began,
    )
    write_results(folder / "metrics.json", metrics)
    return metrics


# ------------------------------------------------------------------------- the run


def _included(cfg: Config) -> list[str]:
    path = Path(cfg.paths.processed) / "cases.json"
    try:
        return list(json.loads(path.read_text(encoding="utf-8"))["included"])
    except (OSError, KeyError, ValueError) as exc:
        raise PersonalizeError(
            f"cannot read the included cases from {path} ({exc}); run `seizure build-data` "
            "(make data) first"
        ) from exc


def run_personalize(
    cfg: Config, cases: Sequence[str] | None = None, *, jobs: int = 4
) -> dict[str, Any]:
    """Every stage of every included patient (or of ``cases``); writes and returns the
    run's ``results.json``."""
    included = _included(cfg)
    selected = list(included) if cases is None else sorted(cases)
    outside = sorted(set(selected) - set(included))
    if outside:
        raise PersonalizeError(f"case(s) {outside} are not included; included: {included}")
    if not selected:
        raise PersonalizeError("no included cases to run")
    tasks = [t for t in base_tasks(cfg, included) if set(t.test_cases) & set(selected)]
    needed = sorted({c for t in tasks for c in t.train_cases} | set(selected))
    for case in needed:  # every cache opens and every patient has a test block, or fail now
        try:
            data = CaseData(case, cfg)
        except Exception as exc:
            raise PersonalizeError(f"{case}: {exc}") from exc
        if case in selected:
            _test_rows(data, cfg)
    log.info(
        "personalising %d patients: %d base models, %d workers",
        len(selected),
        len(tasks),
        jobs,
    )
    bases, stages = _run_jobs(tasks, selected, cfg, jobs)
    results = _assemble(cfg, selected, tasks, bases, stages)
    write_results(run_dir(cfg) / RESULTS_FILE, results)
    return results


def _run_jobs(
    tasks: Sequence[BaseTask], selected: Sequence[str], cfg: Config, jobs: int
) -> tuple[dict[str, dict], dict[str, dict[str, dict]]]:
    """Run the base models and the reference first; each patient's stages once its base
    model is done."""
    bases: dict[str, dict] = {}
    stages: dict[str, dict[str, dict]] = {c: {} for c in selected}
    failures: list[str] = []
    patients_of = {t.name: [c for c in t.test_cases if c in selected] for t in tasks}

    def record(kind: str, key: str, result: Any) -> None:
        if kind == "base":
            bases[key] = result
            log.info(
                "base %s: %s, validation AUC %.4f (epoch %d of %d)",
                key,
                "resumed" if result.get("resumed") else "trained",
                result["best_val_auc"],
                result["best_epoch"],
                result["epochs_run"],
            )
        elif kind == "ps":
            stages[key]["ps"] = result
            log.info("%s ps: %s", key, _brief(result))
        else:
            for m in result:
                stages[key][m["stage"]] = m
                log.info("%s %s: %s", key, m["stage"], _brief(m))

    if jobs <= 1:
        for task in tasks:
            try:
                record("base", task.name, run_base(task, cfg))
            except Exception as exc:
                failures.append(f"base {task.name}: {type(exc).__name__}: {exc}")
                continue
            for case in patients_of[task.name]:
                try:
                    record("patient", case, run_patient(case, task.name, cfg))
                except Exception as exc:
                    failures.append(f"{case}: {type(exc).__name__}: {exc}")
        for case in selected:
            try:
                record("ps", case, run_ps(case, cfg))
            except Exception as exc:
                failures.append(f"{case} ps: {type(exc).__name__}: {exc}")
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            pending: dict[Future, tuple[str, str]] = {}
            for task in tasks:
                pending[pool.submit(run_base, task, cfg)] = ("base", task.name)
            for case in selected:
                pending[pool.submit(run_ps, case, cfg)] = ("ps", case)
            while pending:
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    kind, key = pending.pop(future)
                    try:
                        result = future.result()
                    except Exception as exc:
                        failures.append(f"{kind} {key}: {type(exc).__name__}: {exc}")
                        continue
                    record(kind, key, result)
                    if kind == "base":
                        for case in patients_of[key]:
                            pending[pool.submit(run_patient, case, key, cfg)] = ("patient", case)
    if failures:
        raise PersonalizeError(f"{len(failures)} job(s) failed:\n  " + "\n  ".join(failures))
    return bases, stages


def patient_result(saved: dict[str, Any]) -> PatientResult:
    """A :class:`PatientResult` from its dictionary, as metrics.json stores it (a NaN false
    alarm rate, for a patient without interictal test time, is stored as null)."""
    values = dict(saved)
    if values.get("fpr_per_h") is None:
        values["fpr_per_h"] = math.nan
    return PatientResult(**values)


def _brief(metrics: dict[str, Any]) -> str:
    if metrics.get("missing"):
        return f"missing ({metrics['missing']})"
    p = patient_result(metrics["patient"])
    carried = f", carried from {metrics['carried_from']}" if metrics.get("carried_from") else ""
    return (
        f"sensitivity {p.sensitivity:.2f}, FPR/h {p.fpr_per_h:.2f}, IoC {p.ioc:.3f}, "
        f"p {p.p_value:.3g}{carried}"
    )


def _assemble(
    cfg: Config,
    selected: Sequence[str],
    tasks: Sequence[BaseTask],
    bases: dict[str, dict],
    stages: dict[str, dict[str, dict]],
) -> dict[str, Any]:
    names = stage_names(cfg)
    patients: dict[str, dict[str, Any]] = {}
    by_stage: dict[str, list[PatientResult]] = {s: [] for s in names}
    for case in selected:
        row: dict[str, Any] = {}
        for stage in names:
            m = stages[case].get(stage)
            if m is None:
                raise PersonalizeError(f"{case} {stage}: no result")
            if m.get("missing"):
                row[stage] = {"missing": m["missing"]}
                continue
            result = patient_result(m["patient"])
            by_stage[stage].append(result)
            row[stage] = {
                "profile_id": m["profile"]["profile_id"],
                "profile_sha256": m["profile"]["sha256"],
                "input_shift": m["profile"]["input_shift"],
                "threshold": m["threshold"]["value"],
                "threshold_source": m["threshold"]["source"],
                "carried_from": m.get("carried_from"),
                "result": result.to_dict(),
            }
        patients[case] = row
    alpha = cfg.evaluation.alpha
    summary = {}
    for stage in names:
        results = by_stage[stage]
        if not results:
            continue
        summary[stage] = {
            **summarize(stage, results, alpha).to_dict(),
            "median_ioc": float(np.median([r.ioc for r in results])),
            "n_profiles": len(results),
            "n_carried": sum(1 for c in selected if (patients[c][stage] or {}).get("carried_from")),
        }
    base_rows = [
        {
            "fold": t.name,
            "held_out": list(t.held_out),
            "train_cases": list(t.train_cases),
            "population_input_shift": bases[t.name]["population_input_shift"],
            "best_val_auc": bases[t.name]["best_val_auc"],
            "best_epoch": bases[t.name]["best_epoch"],
            "epochs_run": bases[t.name]["epochs_run"],
            "threshold": bases[t.name]["threshold"]["value"],
            "threshold_interictal_h": bases[t.name]["threshold"]["interictal_h"],
        }
        for t in tasks
    ]
    pc = cfg.personalize
    return {
        **provenance(cfg),
        "note": NOT_A_DEVICE,
        "run": {
            "variant": cfg.model.variant,
            "n_channels": cfg.n_channels,
            "channels": list(cfg.data.channels),
            "config_sha256": config_hash(cfg),
            "stages": list(names),
        },
        "protocol": {
            "test_blocks_from": test_block_index(cfg),
            "calib_minutes": pc.calib_minutes,
            "adabn_minutes": pc.adabn_minutes,
            "adabn": pc.adabn,
            "ft_after_seizures": list(pc.ft_after_seizures),
            "finetune_layers": list(pc.finetune_layers),
            "ft_epochs": pc.ft_epochs,
            "ft_lr": pc.ft_lr,
            "ft_qat_epochs": pc.ft_qat_epochs,
            "lr_qat": cfg.train.lr_qat,
            "base_epoch_windows": pc.base_epoch_windows,
            "epochs_fp32": cfg.train.epochs_fp32,
            "epochs_qat": cfg.train.epochs_qat,
            "early_stop_patience": cfg.train.early_stop_patience,
            "target_fpr_per_h": cfg.alarms.target_fpr_per_h,
            "smooth_windows": cfg.alarms.smooth_windows,
            "refractory_s": cfg.refractory_s,
            "percentile_step": PERCENTILE_STEP,
            "min_val_interictal_h": MIN_VAL_INTERICTAL_H,
            "boundary_buffer_min": cfg.splits.boundary_buffer_min,
            "val_tail_fraction": cfg.splits.val_tail_fraction,
            "alpha": cfg.evaluation.alpha,
            "surrogates": cfg.evaluation.surrogates,
            "scores": "golden integer model (seizure.golden.cnn_int) on each stage's profile",
        },
        "cases": list(selected),
        "base_models": base_rows,
        "summary": summary,
        "patients": patients,
    }
