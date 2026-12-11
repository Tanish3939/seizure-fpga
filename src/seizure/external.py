"""The one external test, on Siena (SPEC.md, Task 10.4; R7): ``seizure external-test``.

R7: the test runs once, after ``git tag frozen-v1``. :func:`check_frozen` refuses unless
the tag exists, the working tree is clean (untracked files included) and HEAD is the
tagged commit (decision D93), and a finished run, ``<results>/external/siena/results.json``,
is never repeated. Nothing is tuned on Siena: every number comes from the config, Phase
6's protocol and decisions fixed before the data was seen (D91, D93). The filter is the
config's, N3's 60 Hz notch included, although Siena was recorded on 50 Hz mains.

1. CHB-MIT's int16 units: the most common microvolts per count of the included CHB-MIT
   cases' timelines (N2). Siena is scaled to them.
2. Siena's patients become Phase 1 cases (:mod:`seizure.data.siena`) under
   ``<interim>/siena`` and ``<processed>/siena``. A patient that cannot be mapped is
   dropped and listed; inclusion needs one scorable leading seizure (D91).
3. Phase 3's golden filter over the included patients' caches.
4. The base model: Phase 6's cross-patient recipe trained on every included CHB-MIT
   patient, saved in ``<results>/external/base_model``.
5. Each included patient's stages, scored with the golden integer model (Phase 6's code):
   ``base``, ``calibA`` and, with at least two scorable leading seizures, ``ftB1``. The
   test windows are those after everything the last stage uses: blocks 1… when ftB1
   runs, else every window from the boundary buffer after the calibration period on,
   which must hold the whole preictal span of the patient's one scorable leading
   seizure. Profiles and metrics go to ``<results>/external/siena/<patient>/<stage>/``.
6. ``<results>/external/siena/results.json``: the data table, the dropped and the
   unevaluated patients, each stage's per-patient results and, per stage, the share of
   patients above chance at ``evaluation.alpha`` (Task 10.4).
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from seizure.config import Config, config_hash
from seizure.data.build import provenance
from seizure.data.download import SUMS_NAME, sha256_file
from seizure.data.edf_io import EdfError
from seizure.data.filtered import filter_case
from seizure.data.labels import LabelParams, preictal_span
from seizure.data.siena import (
    SIENA_MAINS_HZ,
    SIENA_MIN_LEADING,
    SienaError,
    build_siena_case,
    list_patients,
)
from seizure.data.timeline import Timeline, TimelineError, case_scale
from seizure.eval.metrics import summarize
from seizure.eval.report import NOT_A_DEVICE, write_results
from seizure.golden.filter_coeffs import design_sos, quantize_sos
from seizure.personalize.pipeline import (
    STAGE_ID_OFFSET,
    BaseTask,
    PersonalizeError,
    StagePlan,
    _load_base,
    calibration_rows,
    patient_result,
    run_base,
    run_stages,
)
from seizure.train.dataset import CaseData, DatasetError

__all__ = [
    "BASE_NAME",
    "FROZEN_TAG",
    "ExternalError",
    "check_frozen",
    "results_path",
    "run_external_test",
    "siena_config",
    "siena_profile_id",
]

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN_TAG = "frozen-v1"
EXTERNAL_DIR = Path("external")
BASE_NAME = "xp_all_chbmit"
STAGES = ("base", "calibA", "ftB1")
#: Siena profile IDs: 500000 + patient number × 1000 + 100 + the stage's index (Phase 6's
#: rule for CHB-MIT gives chbNN's NN × 1000 + 100 + index, all below 100000).
SIENA_ID_BASE = 500_000
DATASET = {
    "name": "Siena Scalp EEG Database",
    "version": "1.0.0",
    "doi": "10.13026/5d4a-j060",
    "licence": "CC BY 4.0",
    "url": "https://physionet.org/content/siena-scalp-eeg/1.0.0/",
}


class ExternalError(RuntimeError):
    """The external test cannot run (R7's guard, missing inputs) or failed."""


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=False
    )


def check_frozen(repo: Path = REPO_ROOT) -> str:
    """R7's guard: the commit ``frozen-v1`` tags, if the working tree is clean and HEAD
    is that commit; :class:`ExternalError` otherwise."""
    tag = _git(repo, "rev-parse", "--verify", "--quiet", f"refs/tags/{FROZEN_TAG}^{{commit}}")
    if tag.returncode != 0:
        raise ExternalError(
            f"no tag {FROZEN_TAG}: the Siena test runs once, after `git tag {FROZEN_TAG}` (R7)"
        )
    status = _git(repo, "status", "--porcelain", "--untracked-files=all")
    if status.returncode != 0:
        raise ExternalError(f"git status failed: {status.stderr.strip()}")
    dirty = [line[3:] for line in status.stdout.splitlines() if line.strip()]
    if dirty:
        more = f" and {len(dirty) - 10} more" if len(dirty) > 10 else ""
        raise ExternalError(
            f"the working tree is dirty (R7): {', '.join(dirty[:10])}{more}; commit or "
            "remove these first"
        )
    tagged = tag.stdout.strip()
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    if head != tagged:
        raise ExternalError(
            f"HEAD is {head[:12]}, not {FROZEN_TAG} ({tagged[:12]}): run the test from the "
            "tagged commit (decision D93)"
        )
    return tagged


def results_path(cfg: Config) -> Path:
    """``<results>/external/siena/results.json``."""
    return Path(cfg.paths.results) / EXTERNAL_DIR / "siena" / "results.json"


def siena_config(cfg: Config) -> Config:
    """``cfg`` with Siena's case folders (``<interim>/siena``, ``<processed>/siena``) and
    the notch at Siena's mains frequency (decisions D93); nothing else changes."""
    paths = cfg.paths.model_copy(
        update={
            "interim": str(Path(cfg.paths.interim) / "siena"),
            "processed": str(Path(cfg.paths.processed) / "siena"),
        }
    )
    notch = cfg.filter.model_copy(update={"notch_hz": SIENA_MAINS_HZ})
    return cfg.model_copy(update={"paths": paths, "filter": notch})


def sums_digest(cfg: Config) -> str | None:
    """SHA-256 of the SHA256SUMS.txt that every downloaded Siena file was checked against."""
    path = Path(cfg.paths.raw_siena) / SUMS_NAME
    return sha256_file(path) if path.is_file() else None


def siena_profile_id(patient: str, stage: str) -> int:
    return SIENA_ID_BASE + int(patient[2:]) * 1000 + STAGE_ID_OFFSET + STAGES.index(stage)


def _included_chbmit(cfg: Config) -> list[str]:
    path = Path(cfg.paths.processed) / "cases.json"
    try:
        return list(json.loads(path.read_text(encoding="utf-8"))["included"])
    except (OSError, KeyError, ValueError) as exc:
        raise ExternalError(f"cannot read the included CHB-MIT cases from {path} ({exc})") from exc


def chbmit_scale(cfg: Config, cases: list[str]) -> tuple[float, dict[str, float]]:
    """The most common microvolts per count over the CHB-MIT cases' timelines (N2)."""
    scales: dict[str, float] = {}
    for case in cases:
        try:
            timeline = Timeline.load(Path(cfg.paths.interim) / case / "timeline.json")
        except (OSError, ValueError, KeyError, TypeError, TimelineError) as exc:
            raise ExternalError(f"{case}: no CHB-MIT timeline ({exc})") from exc
        if timeline.uv_per_count is not None:
            scales[case] = float(timeline.uv_per_count)
    value = case_scale(scales.values())
    if value is None:
        raise ExternalError("no included CHB-MIT case gives a scale")
    return value, scales


def _plan(patient: str, data: CaseData, cfg: Config, out_root: Path) -> StagePlan:
    """The patient's stages and test windows (see the module docstring)."""
    ft_after = (1,) if len(data.blocks) >= 2 else ()
    test_k = max(ft_after, default=0)
    after_s = 0.0
    if test_k == 0:
        es = data.eval_stream
        n_calib = round(cfg.personalize.calib_minutes * 60.0 / cfg.data.eval_hop_s)
        calib = calibration_rows(es, n_calib)
        after_s = float(es["t_end"][calib[-1]]) + cfg.splits.boundary_buffer_min * 60.0
        lo, _ = preictal_span(data.blocks[0].onset_s, LabelParams.from_config(cfg))
        if lo < after_s:
            raise PersonalizeError(
                f"its one scorable leading seizure's preictal span starts at {lo:.0f} s, before "
                f"the calibration period and buffer end ({after_s:.0f} s)"
            )
    stages = ("base", "calibA", *(f"ftB{k}" for k in ft_after))
    return StagePlan(
        ft_after=ft_after,
        test_k=test_k,
        out_dir=out_root / patient,
        profile_ids={s: siena_profile_id(patient, s) for s in stages},
        base_name=BASE_NAME,
        test_after_s=after_s,
    )


def run_external_test(cfg: Config, *, frozen_commit: str | None = None) -> dict[str, Any]:
    """Steps 1 to 6 of the module docstring; writes and returns ``results.json``. The
    caller checks R7 (:func:`check_frozen`) first; ``frozen_commit`` is recorded."""
    out = results_path(cfg)
    if out.exists():
        raise ExternalError(f"the external test has already run: {out} exists (R7)")
    began = time.monotonic()
    raw_dir = Path(cfg.paths.raw_siena)
    if not raw_dir.is_dir():
        raise ExternalError(
            f"no Siena data at {raw_dir}: run `make siena-data` (seizure download with "
            "--set data.dataset=siena) first"
        )
    patients = list_patients(raw_dir)
    if not patients:
        raise ExternalError(f"{raw_dir} holds no patient folders (PNxx)")
    included_chb = _included_chbmit(cfg)
    uv_per_count, by_case = chbmit_scale(cfg, included_chb)
    log.info("Siena scaled to %.6g µV per count (CHB-MIT's most common scale)", uv_per_count)

    # 2. Siena's patients as Phase 1 cases.
    scfg = siena_config(cfg)
    cases, dropped = [], []
    for patient in patients:
        try:
            case = build_siena_case(patient, raw_dir, scfg, cfg, uv_per_count)
        except (SienaError, EdfError, TimelineError) as exc:
            log.warning("Siena %s dropped: %s", patient, exc)
            dropped.append({"patient": patient, "reason": str(exc)})
            continue
        log.info(
            "Siena %s: %d seizures, %d scorable leading, %.2f h interictal; %s",
            patient,
            case.n_seizures,
            case.n_scorable,
            case.interictal_h,
            "included" if case.included else "; ".join(case.reasons),
        )
        cases.append(case)
    included = [c.patient for c in cases if c.included]

    # 3. The golden filter's caches (Phase 3) for the included patients.
    coeffs = quantize_sos(design_sos(scfg), scfg.filter.coef_frac_bits)
    for patient in included:
        filter_case(patient, scfg, coeffs)

    # 4. The base model, on every included CHB-MIT patient.
    base_out = Path(cfg.paths.results) / EXTERNAL_DIR / "base_model"
    task = BaseTask(BASE_NAME, (), tuple(included_chb), ())
    base_metrics = run_base(task, cfg, out=base_out) if included else None
    base = _load_base(cfg, BASE_NAME, out=base_out) if included else None

    # 5. The stages of every included patient.
    out_root = out.parent
    per_patient: dict[str, dict[str, Any]] = {}
    not_evaluated = []
    for patient in included:
        assert base is not None
        try:
            data = CaseData(patient, scfg, shifts={})
            plan = _plan(patient, data, cfg, out_root)
            metrics = run_stages(patient, data, base, plan, scfg)
        except (PersonalizeError, DatasetError) as exc:
            log.warning("Siena %s not evaluated: %s", patient, exc)
            not_evaluated.append({"patient": patient, "reason": str(exc)})
            continue
        per_patient[patient] = {
            "stages": [m["stage"] for m in metrics],
            "test": {
                "first_block": plan.test_k,
                "from_s": plan.test_after_s,
                "rule": (
                    "blocks after the first scorable leading seizure's"
                    if plan.test_k
                    else "every window from the buffer after the calibration period"
                ),
            },
            "results": {m["stage"]: m["patient"] for m in metrics},
        }

    # 6. Per stage: the share of evaluated patients above chance.
    summary = {}
    for stage in STAGES:
        found = [
            patient_result(p["results"][stage])
            for p in per_patient.values()
            if stage in p["results"]
        ]
        summary[stage] = asdict(summarize(stage, found, cfg.evaluation.alpha)) if found else None
    results = {
        **provenance(cfg),
        "siena_config_sha256": config_hash(scfg),
        "task": "SPEC.md Task 10.4",
        "note": NOT_A_DEVICE,
        "frozen": {"tag": FROZEN_TAG, "commit": frozen_commit},
        "dataset": {**DATASET, "sha256sums_sha256": sums_digest(cfg)},
        "protocol": {
            "sph_min": cfg.labels.sph_min,
            "sop_min": cfg.labels.sop_min,
            "leading_gap_min": cfg.labels.leading_gap_min,
            "interictal_margin_h": cfg.labels.interictal_margin_h,
            "min_scorable_leading_seizures": SIENA_MIN_LEADING,
            "min_interictal_h": cfg.labels.min_interictal_h,
            "max_seizures_per_day": cfg.labels.max_seizures_per_day,
            "stages": list(STAGES),
            "ftB1_needs_scorable_leading": 2,
            "notch_hz": scfg.filter.notch_hz,
            "chbmit_notch_hz": cfg.filter.notch_hz,
            "alpha": cfg.evaluation.alpha,
            "model": "golden integer model (Phase 5), Phase 6's stages",
            "tuned_on_siena": "nothing (R7)",
        },
        "chbmit_scale": {"uv_per_count": uv_per_count, "by_case": by_case},
        "patients": [c.to_dict() for c in cases],
        "dropped": dropped,
        "included": included,
        "not_evaluated": not_evaluated,
        "base_model": None
        if base_metrics is None
        else {
            "name": BASE_NAME,
            "train_cases": base_metrics["train_cases"],
            "threshold": base_metrics["threshold"]["value"],
            "population_input_shift": base_metrics["population_input_shift"],
            "path": str(base_out),
        },
        "results": per_patient,
        "summary": summary,
        "seconds": time.monotonic() - began,
    }
    write_results(out, results)
    return results
