"""Phase 1 driver behind ``seizure build-data`` (SPEC.md, Tasks 1.4-1.8).

For every case: parse the summary, build the timeline and raw int16 caches, label
seizures and windows, cut blocks, write the window tables, decide inclusion, and for
included cases build the folds and prove each one leak-free (:func:`check_fold`). Then
write the case table, the cross-patient folds and ``reports/phase1_data.md``.

Outputs (paths from the config):

- ``<interim>/<case>/timeline.json`` and ``<interim>/<case>/raw/<file>.npy``
- ``<processed>/<case>/windows.npz`` and ``<processed>/<case>/folds.json``
- ``<processed>/cases.json`` and ``<processed>/cross_patient_folds.json``
- the Markdown report (default ``reports/phase1_data.md``)

``build-data`` refuses to run on files that ``seizure download`` has not verified.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from seizure.config import Config, config_hash
from seizure.data.chbmit_summary import parse_summary
from seizure.data.download import (
    SUMS_NAME,
    DownloadError,
    case_of,
    parse_sha256sums,
    sha256_file,
    unverified_files,
)
from seizure.data.labels import (
    INTERICTAL,
    PREICTAL,
    SCORABLE_MIN_COVERAGE,
    LabelParams,
    decide_inclusion,
    seizure_labels,
)
from seizure.data.splits import (
    Fold,
    check_fold,
    cross_patient_folds,
    fold_class_counts,
    make_blocks,
    make_folds,
    save_folds,
)
from seizure.data.timeline import Timeline, TimelineError, build_timeline, list_edf_files
from seizure.data.windows import WindowParams, build_windows, save_windows

__all__ = ["BuildError", "CaseResult", "build_all", "build_case", "provenance", "write_report"]

log = logging.getLogger(__name__)

RECORDS_WITH_SEIZURES = "RECORDS-WITH-SEIZURES"
DEFAULT_REPORT = Path("reports/phase1_data.md")
VALIDATION_RULE = "per_class_tail"  # decision D26 (docs/decisions.md)


class BuildError(RuntimeError):
    """``build-data`` cannot run or a case failed."""


@dataclass(frozen=True)
class CaseResult:
    """One row of the Phase 1 report (Task 1.8) plus what the later phases need."""

    case: str
    n_files: int
    recorded_h: float
    usable_h: float
    dropped_files: tuple[str, ...]  # files without every configured channel
    n_seizures: int
    n_leading: int
    n_scorable: int
    interictal_h: float  # eval-stream windows labelled interictal x eval hop
    preictal_h: float
    seizures_per_day: float
    included: bool
    reasons: tuple[str, ...]
    n_blocks: int
    n_folds: int
    leakage_check: str
    n_train_windows: int
    n_eval_windows: int
    median_train_windows: float  # per LOSO fold; 0 when the case has no folds
    median_val_windows: float
    loso_train_missing: dict[str, int]  # LOSO folds whose training set lacks each class
    loso_val_missing: dict[str, int]  # LOSO folds whose validation set lacks each class
    notes: tuple[str, ...]


def provenance(cfg: Config) -> dict[str, object]:
    """Config hash, git commit and seed for every JSON this phase writes (R12)."""
    return {
        "config_sha256": config_hash(cfg),
        "git_commit": _git_commit(),
        "seed": cfg.seed,
        "generated_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }


def build_case(case: str, cfg: Config) -> CaseResult:
    """Build every Phase 1 output for one case."""
    raw_dir = Path(cfg.paths.raw_chbmit)
    case_dir = raw_dir / case
    interim = Path(cfg.paths.interim) / case
    processed = Path(cfg.paths.processed) / case
    summary = parse_summary(case_dir / f"{case}-summary.txt")
    edfs = list_edf_files(case_dir)
    listed = {entry.name for entry in summary.files}
    annotated = _annotated_files(raw_dir, case)
    unlisted_free = [p.name for p in edfs if p.name not in listed and p.name not in annotated]

    timeline_path = interim / "timeline.json"
    previous = None
    if timeline_path.is_file():
        try:
            previous = Timeline.load(timeline_path)
        except (OSError, ValueError, KeyError, TypeError, TimelineError):
            previous = None  # rebuilt from scratch below
    timeline = build_timeline(
        case,
        edfs,
        summary,
        channels=cfg.data.channels,
        fs=float(cfg.data.fs),
        raw_cache_dir=interim / "raw",
        unlisted_seizure_free=unlisted_free,
        previous=previous,
    )
    timeline.save(timeline_path)

    label_params = LabelParams.from_config(cfg)
    window_params = WindowParams.from_config(cfg)
    flags = seizure_labels(timeline, label_params)
    blocks = make_blocks(timeline.seizures, flags.scorable_ids, timeline.end_s, label_params)
    train, stream = build_windows(timeline, flags, label_params, window_params, blocks)
    save_windows(processed / "windows.npz", train, stream)

    hop_h = cfg.data.eval_hop_s / 3600.0
    interictal_h = float(np.count_nonzero(stream["label"] == INTERICTAL)) * hop_h
    preictal_h = float(np.count_nonzero(stream["label"] == PREICTAL)) * hop_h
    inclusion = decide_inclusion(
        len(flags.scorable_ids),
        interictal_h,
        len(timeline.seizures),
        timeline.recorded_s,
        label_params,
    )

    folds = []
    leakage = "not applicable (case not included)"
    if inclusion.included:
        folds = make_folds(
            train,
            stream,
            blocks,
            buffer_s=cfg.splits.boundary_buffer_min * 60.0,
            val_fraction=cfg.splits.val_tail_fraction,
            window_samples=cfg.data.window_samples,
        )
        starts = [seg.start_s for seg in timeline.segments]
        for fold in folds:
            check_fold(fold, train, stream, blocks, starts, timeline.fs, cfg.data.window_samples)
        leakage = f"passed ({len(folds)} folds)"
    class_counts = {fold.name: fold_class_counts(fold, train, stream) for fold in folds}
    loso_counts = [class_counts[f.name] for f in folds if f.scheme == "loso"]
    save_folds(
        processed / "folds.json",
        case,
        blocks,
        folds,
        meta={
            **provenance(cfg),
            "included": inclusion.included,
            "reasons": list(inclusion.reasons),
            "boundary_buffer_min": cfg.splits.boundary_buffer_min,
            "validation": VALIDATION_RULE,
            "val_tail_fraction": cfg.splits.val_tail_fraction,
            "leakage_check": leakage,
            "class_counts": class_counts,
        },
    )
    return CaseResult(
        case=case,
        n_files=len(timeline.segments),
        recorded_h=timeline.recorded_s / 3600.0,
        usable_h=timeline.usable_s / 3600.0,
        dropped_files=tuple(seg.file for seg in timeline.segments if not seg.usable),
        n_seizures=len(timeline.seizures),
        n_leading=sum(flags.leading),
        n_scorable=len(flags.scorable_ids),
        interictal_h=interictal_h,
        preictal_h=preictal_h,
        seizures_per_day=inclusion.seizures_per_day,
        included=inclusion.included,
        reasons=inclusion.reasons,
        n_blocks=len(blocks),
        n_folds=len(folds),
        leakage_check=leakage,
        n_train_windows=int(train.size),
        n_eval_windows=int(stream.size),
        median_train_windows=_median_rows(folds, "train_rows"),
        median_val_windows=_median_rows(folds, "val_rows"),
        loso_train_missing=_missing_classes(loso_counts, "train"),
        loso_val_missing=_missing_classes(loso_counts, "val"),
        notes=timeline.notes,
    )


def build_all(
    cfg: Config,
    cases: Sequence[str] | None = None,
    *,
    jobs: int = 4,
    report_path: Path = DEFAULT_REPORT,
) -> list[CaseResult]:
    """Build every selected case (all cases in ``SHA256SUMS.txt`` when ``cases`` is None)."""
    if cfg.data.dataset != "chbmit":
        raise BuildError("build-data handles CHB-MIT only; Siena comes in Phase 10")
    raw_dir = Path(cfg.paths.raw_chbmit)
    try:
        available = _listed_cases(raw_dir)
        selected = sorted(available if cases is None else cases)
        unknown = sorted(set(selected) - set(available))
        if unknown:
            raise BuildError(f"unknown case(s) {unknown}; {SUMS_NAME} lists {available}")
        missing = unverified_files(raw_dir, selected)
    except DownloadError as exc:
        raise BuildError(str(exc)) from exc
    if missing:
        shown = ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else "")
        raise BuildError(
            f"{len(missing)} file(s) are missing or not verified ({shown}); "
            "run `seizure download` (make data) first"
        )

    results: dict[str, CaseResult] = {}
    failures: list[str] = []
    log.info("building %d case(s) with %d worker(s)", len(selected), jobs)
    if jobs <= 1:
        for case in selected:
            try:
                results[case] = build_case(case, cfg)
                _log_case(results[case])
            except Exception as exc:  # report every failing case, then stop
                failures.append(f"{case}: {type(exc).__name__}: {exc}")
                log.error("%s failed: %s", case, exc)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = {pool.submit(build_case, case, cfg): case for case in selected}
            for future in as_completed(futures):
                case = futures[future]
                try:
                    results[case] = future.result()
                    _log_case(results[case])
                except Exception as exc:  # report every failing case, then stop
                    failures.append(f"{case}: {type(exc).__name__}: {exc}")
                    log.error("%s failed: %s", case, exc)
    if failures:
        raise BuildError(f"{len(failures)} case(s) failed:\n  " + "\n  ".join(failures))

    ordered = [results[case] for case in selected]
    meta = {**provenance(cfg), "sha256sums_sha256": sha256_file(raw_dir / SUMS_NAME)}
    processed = Path(cfg.paths.processed)
    included = [r.case for r in ordered if r.included]
    _write_json(
        processed / "cases.json",
        {**meta, "cases": [asdict(r) for r in ordered], "included": included},
    )
    _write_json(
        processed / "cross_patient_folds.json",
        {
            **meta,
            "same_subject_groups": [list(g) for g in cfg.splits.same_subject_groups],
            "folds": cross_patient_folds(included, cfg.splits.same_subject_groups),
        },
    )
    checks = dataset_checks(raw_dir, selected)
    write_report(ordered, cfg, Path(report_path), meta, checks)
    return ordered


def dataset_checks(raw_dir: Path, cases: Sequence[str]) -> list[str]:
    """Cross-check the files with seizures in the summaries, RECORDS-WITH-SEIZURES and the
    ``.seizures`` annotation files. Disagreements are reported; the summaries are used."""
    raw_dir = Path(raw_dir)
    in_summary, in_records, annotated = set(), set(), set()
    for case in cases:
        summary = parse_summary(raw_dir / case / f"{case}-summary.txt")
        in_summary |= {f"{case}/{e.name}" for e in summary.files if e.seizures}
        annotated |= {f"{case}/{name}" for name in _seizure_files(raw_dir, case)}
        in_records |= {f"{case}/{name}" for name in _records_with_seizures(raw_dir, case)}
    notes = []
    for label, other in ((RECORDS_WITH_SEIZURES, in_records), (".seizures files", annotated)):
        only_summary = sorted(in_summary - other)
        only_other = sorted(other - in_summary)
        if only_summary or only_other:
            notes.append(
                f"Files with seizures in the summaries but not in {label}: "
                f"{', '.join(only_summary) or 'none'}; in {label} but not in the "
                f"summaries: {', '.join(only_other) or 'none'}. The summaries are used."
            )
        else:
            notes.append(f"The summaries and {label} agree on which files hold seizures.")
    return notes


def write_report(
    results: Sequence[CaseResult],
    cfg: Config,
    path: Path,
    meta: dict[str, object],
    checks: Sequence[str] = (),
) -> None:
    """``reports/phase1_data.md``: one row per case (Task 1.8), folds, and every logged note."""
    lab = cfg.labels
    included = [r for r in results if r.included]
    total_folds = sum(r.n_folds for r in included)
    lines = [
        "# Phase 1: CHB-MIT data pipeline",
        "",
        "> **Research demonstrator, not a medical device.** This report describes public",
        "> recordings prepared for an engineering study. Nothing here predicts seizures for",
        "> patients. (R15)",
        "",
        f"Generated by `seizure build-data` (`make data`) on {meta['generated_utc']} from "
        f"commit `{meta['git_commit']}`, config SHA-256 `{meta['config_sha256']}`, seed "
        f"{meta['seed']}. Do not edit by hand.",
        "",
        "## Rules applied",
        "",
        f"- Channels {', '.join(cfg.data.channels)} at {cfg.data.fs:g} Hz; a file without all "
        "of them is dropped.",
        f"- Leading seizure: onset at least {lab.leading_gap_min} min after the previous "
        "seizure's offset; the first seizure is always leading.",
        f"- Scorable: at least {SCORABLE_MIN_COVERAGE:.0%} of `[onset - {lab.sph_min + lab.sop_min}"
        f" min, onset - {lab.sph_min} min]` recorded with all channels (SPH {lab.sph_min} min, "
        f"SOP {lab.sop_min} min).",
        f"- Interictal: at least {lab.interictal_margin_h:g} h from every seizure. Interictal "
        f"hours count the {cfg.data.eval_hop_s:g} s evaluation windows labelled interictal.",
        f"- Included: at least {lab.min_leading_seizures} scorable leading seizures, at least "
        f"{lab.min_interictal_h:g} interictal hours, and at most {lab.max_seizures_per_day:g} "
        "seizures per recorded day.",
        f"- Folds: leave one scorable leading seizure out. Training and validation windows "
        f"within {cfg.splits.boundary_buffer_min} min of the test block are dropped. "
        f"Validation is the last {cfg.splits.val_tail_fraction:.0%} (by time) of each class "
        "in the training fold: the latest seizures, each with all of its preictal windows, "
        "and the latest interictal windows; the validation stream runs from that interictal "
        "cut on. Validation windows that share a sample with a training window are dropped. "
        "The chronological fold equals the last LOSO fold.",
        f"- Settling: windows that start less than {cfg.filter.settle_s:g} s after their "
        "file's start are flagged unsettled, while the filter settles after its reset, and "
        "are left out of every fold, as a recording gap would be (Task 3.4, decision D38). "
        "The window counts below include them; the per-fold counts do not. Interictal hours "
        "for inclusion count every labelled window.",
        "",
        "## Cases",
        "",
        f"**{len(included)} of {len(results)} cases included.** Leakage check: "
        + (
            f"passed on all {total_folds} folds of the included cases: no training or "
            "validation window shares a sample with its test block."
            if included
            else "no included cases, so no folds."
        ),
        "",
        "| Case | Files | Recorded h | Dropped (missing channels) | Seizures | Leading "
        "| Scorable | Interictal h | Included | Reason |",
        "|---|--:|--:|--:|--:|--:|--:|--:|---|---|",
    ]
    for r in results:
        reason = "; ".join(r.reasons) if r.reasons else "meets every rule"
        lines.append(
            f"| {r.case} | {r.n_files} | {r.recorded_h:.1f} | {len(r.dropped_files)} | "
            f"{r.n_seizures} | {r.n_leading} | {r.n_scorable} | {r.interictal_h:.1f} | "
            f"{'yes' if r.included else 'no'} | {reason} |"
        )
    lines.append(
        f"| **All** | {sum(r.n_files for r in results)} | "
        f"{sum(r.recorded_h for r in results):.1f} | "
        f"{sum(len(r.dropped_files) for r in results)} | "
        f"{sum(r.n_seizures for r in results)} | {sum(r.n_leading for r in results)} | "
        f"{sum(r.n_scorable for r in results)} | {sum(r.interictal_h for r in results):.1f} | "
        f"{len(included)} | |"
    )
    lines += [
        "",
        "## Windows and folds",
        "",
        "Train and validation windows per fold are medians over the LOSO folds, after the "
        "boundary buffer. The last two columns count LOSO folds whose training or validation "
        "windows lack a class.",
        "",
        "| Case | Usable h | Preictal h | Seizures/day | Blocks | Folds | Labelled windows "
        "| Eval windows | Train / fold | Val / fold | Leakage check | Train lacks a class "
        "| Val lacks a class |",
        "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|--:|--:|",
    ]
    for r in results:
        lines.append(
            f"| {r.case} | {r.usable_h:.1f} | {r.preictal_h:.2f} | {r.seizures_per_day:.1f} | "
            f"{r.n_blocks} | {r.n_folds} | {r.n_train_windows:,} | {r.n_eval_windows:,} | "
            f"{r.median_train_windows:,.0f} | {r.median_val_windows:,.0f} | {r.leakage_check} | "
            f"{sum(r.loso_train_missing.values())} | {sum(r.loso_val_missing.values())} |"
        )
    n_loso = sum(r.n_blocks for r in included)
    missing = {
        (role, label): sum(getattr(r, f"loso_{role}_missing")[label] for r in included)
        for role in ("train", "val")
        for label in ("preictal", "interictal")
    }
    lines += [
        "",
        f"Of the {n_loso} LOSO folds of the included cases, {missing['train', 'interictal']} "
        f"train without interictal windows and {missing['train', 'preictal']} without "
        f"preictal windows; {missing['val', 'interictal']} validate without interictal "
        f"windows and {missing['val', 'preictal']} without preictal windows. "
        "See `docs/decisions.md` (D26).",
    ]
    lines += ["", "## Notes logged while building", ""]
    for r in results:
        for note in r.notes:
            lines.append(f"- **{r.case}**: {note}")
    if not any(r.notes for r in results):
        lines.append("None.")
    if checks:
        lines += ["", "## Dataset cross-checks", ""]
        lines += [f"- {c}" for c in checks]
    lines += [
        "",
        "## Data and licence",
        "",
        "CHB-MIT Scalp EEG Database v1.0.0 (PhysioNet, Open Data Commons Attribution "
        "License v1.0); citations in the README. Raw data is never committed (R14).",
    ]
    if "sha256sums_sha256" in meta:
        lines += [
            "",
            f"Every raw file was verified against PhysioNet's `{SUMS_NAME}` for the release "
            f"(SHA-256 `{meta['sha256sums_sha256']}`).",
        ]
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, path)


def _listed_cases(raw_dir: Path) -> list[str]:
    sums = raw_dir / SUMS_NAME
    if not sums.is_file():
        raise DownloadError(f"{sums} is missing; run `seizure download` first")
    names = parse_sha256sums(sums.read_text(encoding="utf-8"))
    return sorted({case for case in map(case_of, names) if case})


def _seizure_files(raw_dir: Path, case: str) -> set[str]:
    """EDF names of a case that have a ``.seizures`` annotation file."""
    return {
        p.name[: -len(".seizures")]
        for p in (raw_dir / case).iterdir()
        if p.name.endswith(".edf.seizures") and not p.name.startswith(".")
    }


def _records_with_seizures(raw_dir: Path, case: str) -> set[str]:
    """EDF names of a case listed in RECORDS-WITH-SEIZURES."""
    records = raw_dir / RECORDS_WITH_SEIZURES
    if not records.is_file():
        return set()
    names = set()
    for line in records.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("/")
        if len(parts) == 2 and parts[0] == case:
            names.add(parts[1])
    return names


def _annotated_files(raw_dir: Path, case: str) -> set[str]:
    """EDF names that RECORDS-WITH-SEIZURES or a ``.seizures`` file marks as holding seizures."""
    return _seizure_files(raw_dir, case) | _records_with_seizures(raw_dir, case)


def _missing_classes(counts: Sequence[dict[str, int]], role: str) -> dict[str, int]:
    """How many folds have no ``role`` (train or val) windows of each class."""
    return {
        label: sum(1 for c in counts if c[f"{role}_{label}"] == 0)
        for label in ("preictal", "interictal")
    }


def _median_rows(folds: Sequence[Fold], field: str) -> float:
    counts = [sum(b - a for a, b in getattr(f, field)) for f in folds if f.scheme == "loso"]
    return float(np.median(counts)) if counts else 0.0


def _log_case(result: CaseResult) -> None:
    log.info(
        "%s: %d files, %.1f h, %d seizures (%d scorable leading), %.1f interictal h: %s",
        result.case,
        result.n_files,
        result.recorded_h,
        result.n_seizures,
        result.n_scorable,
        result.interictal_h,
        "included, " + result.leakage_check if result.included else "excluded",
    )


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _git_commit() -> str:
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head + ("-dirty" if dirty else "")
