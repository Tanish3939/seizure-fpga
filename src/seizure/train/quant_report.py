"""The Phase 5 report: FP32 against INT8 (golden) and INT4, the exports and the agreement.

:func:`run_quant_report` reads three results files of one config: the FP32 run of Phase 4,
the INT8 QAT run and the INT4 QAT run (:mod:`seizure.train.train_qat`). It checks that
each was written with the config it should have been, that the three cover the same
folds, and that every exported profile unpacks, validates and has its recorded SHA-256.
Then it writes ``reports/phase5_quant.md`` (SPEC.md, Phase 5 deliverable): per-patient
event metrics of the three models, every exported shift, the share of weights at ±127
and the Brevitas-golden agreement rate.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from seizure.config import Config, hash_matches
from seizure.eval.report import NOT_A_DEVICE, _fix, _num, _p, _pct, json_safe, write_report
from seizure.golden.blob import BlobError, ProfileError, unpack, validate
from seizure.train.train_fp32 import run_dir as fp32_run_dir
from seizure.train.train_qat import QuantError, int4_config, run_dir

__all__ = [
    "DEFAULT_REPORT",
    "QuantRuns",
    "check_profiles",
    "load_runs",
    "render_quant_report",
    "run_quant_report",
]

DEFAULT_REPORT = Path("reports/phase5_quant.md")
#: Task 5.6: the agreement the Brevitas and golden models should reach at least.
AGREEMENT_TARGET = 0.99
_MODELS = ("FP32", "INT8", "INT4")
_LAYERS = ("conv1", "conv2", "conv3", "fc")


@dataclass(frozen=True)
class QuantRuns:
    fp32: dict[str, Any]
    int8: dict[str, Any]
    int4: dict[str, Any]
    paths: dict[str, Path]


def _read(path: Path, cfg: Config, what: str, command: str) -> dict[str, Any]:
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise QuantError(f"no {what} results at {path} ({exc}); run `{command}` first") from exc
    if not hash_matches(results.get("config_sha256"), cfg):
        raise QuantError(f"{path} was written with another config than this one")
    return results


def load_runs(cfg: Config) -> QuantRuns:
    """The FP32, INT8 and INT4 results of ``cfg``, checked to cover the same folds."""
    paths = {
        "FP32": fp32_run_dir(cfg) / "results.json",
        "INT8": run_dir(cfg) / "results.json",
        "INT4": run_dir(int4_config(cfg)) / "results.json",
    }
    fp32 = _read(paths["FP32"], cfg, "FP32", "seizure train")
    int8 = _read(paths["INT8"], cfg, "INT8 QAT", "seizure quant")
    int4 = _read(paths["INT4"], int4_config(cfg), "INT4 QAT", "seizure quant")
    keys = [sorted((f["case"], f["fold"]) for f in r["folds"]) for r in (fp32, int8, int4)]
    if not keys[1] == keys[2]:
        raise QuantError("the INT8 and INT4 runs evaluated different folds")
    if not set(keys[1]) <= set(keys[0]):
        raise QuantError("the QAT runs evaluated folds the FP32 run did not")
    return QuantRuns(fp32, int8, int4, paths)


def check_profiles(int8: Mapping[str, Any]) -> list[str]:
    """Problems with the exported profiles: each must exist, unpack, validate, carry its
    fold's profile ID and match its recorded SHA-256. Empty when all are valid."""
    problems = []
    for e in int8.get("exports", []):
        path = Path(e["path"])
        try:
            blob = path.read_bytes()
            profile = unpack(blob)
            validate(profile)
        except (OSError, BlobError, ProfileError) as exc:
            problems.append(f"{path}: {exc}")
            continue
        if hashlib.sha256(blob).hexdigest() != e["sha256"]:
            problems.append(f"{path}: SHA-256 differs from the results file")
        elif profile.profile_id != e["profile_id"] or list(profile.shifts) != e["shifts"]:
            problems.append(f"{path}: profile ID or shifts differ from the results file")
    trained = {(t["case"], t["fold"]) for t in int8["validation"]["folds"]}
    exported = {(e["case"], e["fold"]) for e in int8.get("exports", [])}
    if trained != exported:
        problems.append(f"folds without a profile: {sorted(trained - exported)}")
    return problems


def run_quant_report(cfg: Config, report_path: Path = DEFAULT_REPORT) -> QuantRuns:
    runs = load_runs(cfg)
    problems = check_profiles(runs.int8)
    if problems:
        raise QuantError("invalid profiles:\n  " + "\n  ".join(problems))
    write_report(Path(report_path), render_quant_report(runs))
    return runs


# --------------------------------------------------------------------------- rendering


def render_quant_report(runs: QuantRuns) -> str:
    fp32, int8, int4 = (json_safe(r) for r in (runs.fp32, runs.int8, runs.int4))
    p = int8["protocol"]
    q = p["quantisation"]
    t = p["training"]
    run = int8["run"]
    agree = int8["agreement"]
    lines = [
        "# Phase 5: Quantisation, export and golden vectors",
        "",
        f"*{NOT_A_DEVICE}*",
        "",
        f"Variant {run['variant']} on {run['n_channels']} channels "
        f"({', '.join(run['channels'])}). INT8 run: config sha256 "
        f"`{int8['config_sha256'][:12]}`, git commit `{int8['git_commit']}`, seed "
        f"{int8['seed']}; INT4 run: config sha256 `{int4['config_sha256'][:12]}`, git commit "
        f"`{int4['git_commit']}`. FP32 numbers are Phase 4's (git commit `{fp32['git_commit']}`). "
        f"Results: `{runs.paths['INT8']}`, `{runs.paths['INT4']}` and `{runs.paths['FP32']}`.",
        "",
        "Every INT8 number in this report comes from the integer golden model "
        "(`golden/cnn_int.py`), which defines the hardware's output; Brevitas only trains "
        "the weights (Phase 5 principle). The INT4 model (4-bit weights and activations) "
        "exists in software only: its numbers are the Brevitas model's.",
        "",
        "## Method",
        "",
        "- **Start.** Each fold's FP32 model from Phase 4, BatchNorm folded into the "
        "convolutions in float64 (N8).",
        f"- **Quantisers (Brevitas {t['brevitas']}).** Input: the integer x8 window as an "
        f"8-bit signed tensor of scale 1. Weights: {q['weights']} "
        "(`Int8WeightPerTensorFixedPoint`). "
        f"Biases: int32 at scale S_w · S_in (`Int32Bias`). Activations: {q['activations']} "
        f"(`Uint8ActPerTensorFixedPoint` with half-up rounding). Max-pooling and the "
        f"rounded global average keep the scale (D52).",
        "- **Calibration.** Activation scales start from "
        f"{q['calibration'].replace(' (D53)', '')}: "
        f"the mean per-batch 99.999th percentile, rounded up to a power of two (D53).",
        f"- **QAT.** Up to {t['max_epochs']} epochs at learning rate {_num(t['lr'])} "
        f"({t['optimizer']}, weight decay {_num(t['weight_decay'])}, batches of "
        f"{t['batch_size']}), with Phase 4's class-balanced sampler and augmentation. "
        f"Training stops after {t['early_stop_patience']} epochs without a better "
        f"{t['early_stop_metric']} (Brevitas model), and the best epoch is kept (D54).",
        "- **Export.** Weights `round(w / S_w)` in [-127, 127]; biases "
        "`round(b / (S_w · S_in))` as int32; shifts `s_l = log2(S_out / (S_w · S_in))`, "
        "integers in [0, 31] (Task 5.4). The FC input scale is conv3's activation scale.",
        f"- **Thresholds.** As in Phase 2, chosen on each fold's validation stream (or "
        f"training-fold interictal scores when validation holds under "
        f"{_num(p['min_val_interictal_h'])} h) for at most {_num(p['target_fpr_per_h'])} false "
        f"alarms per hour, with each model's own scores: golden integer scores for INT8. "
        f"Each profile's `default_alert_thresh` is its LOSO fold's threshold rounded down "
        f"(D56).",
        "",
        "## Across patients",
        "",
        *_summary_table(fp32, int8, int4, p),
        "",
        "## Per patient (leave-one-seizure-out)",
        "",
        *_patient_table(fp32, int8, int4, p),
        "",
        "## Brevitas and golden agreement",
        "",
        *_agreement(agree),
        "",
        "## Exported profiles",
        "",
        *_exports(int8, fp32),
        "",
    ]
    return "\n".join(lines)


def _val(results: Mapping[str, Any]) -> float | None:
    return results["validation"]["mean_auc"]


def _summary_table(
    fp32: Mapping[str, Any], int8: Mapping[str, Any], int4: Mapping[str, Any], p: Mapping[str, Any]
) -> list[str]:
    alpha = _num(p["alpha"])
    rows = [
        f"| Scheme | Model | Patients | Above chance (p < {alpha}) | Median sensitivity | "
        "Median FPR/h | Median TiW | Median window AUC | Mean validation AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scheme in ("loso", "chronological"):
        for name, r in zip(_MODELS, (fp32, int8, int4), strict=True):
            s = r["summary"].get(scheme)
            if s is None:
                continue
            fpr = _fix(s["median_fpr_per_h"], 2)
            if s["n_without_interictal"]:
                fpr += f" ({s['n_without_interictal']} without interictal test time)"
            rows.append(
                f"| {scheme} | {name} | {s['n_patients']} | {s['n_significant']} | "
                f"{_fix(s['median_sensitivity'], 2)} | {fpr} | {_pct(s['median_tiw'])} | "
                f"{_fix(s['median_window_auc'], 3)} | {_fix(_val(r), 4)} |"
            )
    calibrated = [
        np.mean([f["calibrated_val_auc"] for f in r["validation"]["folds"]]) for r in (int8, int4)
    ]
    rows += [
        "",
        "Validation AUC is the mean over trained folds of the window AUC at the kept epoch; "
        "for INT8 and INT4 it is the Brevitas model's (bit-exact with the golden model for "
        "INT8, see below). Right after calibration, before any QAT epoch, the mean was "
        f"{calibrated[0]:.4f} for INT8 and {calibrated[1]:.4f} for INT4; that state is not a "
        "candidate for the kept epoch, so every profile is a QAT model (D54).",
    ]
    return rows


def _triple(values: Sequence[Any], fmt) -> str:
    return " / ".join(fmt(v) for v in values)


def _patient_table(
    fp32: Mapping[str, Any], int8: Mapping[str, Any], int4: Mapping[str, Any], p: Mapping[str, Any]
) -> list[str]:
    by_model = [{q["case"]: q for q in r["patients"].get("loso", [])} for r in (fp32, int8, int4)]
    cases = [q["case"] for q in int8["patients"].get("loso", [])]
    alpha = _num(p["alpha"])
    rows = [
        "Each cell gives FP32 / INT8 / INT4.",
        "",
        f"| Patient | Seizures | Sensitivity | FPR/h | TiW | p (above chance if < {alpha}) | "
        "Window AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for case in cases:
        qs = [m.get(case) for m in by_model]
        if any(q is None for q in qs):
            raise QuantError(f"{case} is missing from a run's patient table")
        sig = [("*" if q["significant"] else "") for q in qs]
        pvals = " / ".join(f"{_p(q['p_value'])}{s}" for q, s in zip(qs, sig, strict=True))
        rows.append(
            f"| {case} | {qs[1]['n_seizures']} | "
            f"{_triple([q['sensitivity'] for q in qs], lambda v: _fix(v, 2))} | "
            f"{_triple([q['fpr_per_h'] for q in qs], lambda v: _fix(v, 2))} | "
            f"{_triple([q['tiw'] for q in qs], _pct)} | {pvals} | "
            f"{_triple([q['window_auc'] for q in qs], lambda v: _fix(v, 3))} |"
        )
    rows += ["", "An asterisk marks a patient above chance (Snyder's test, R4)."]
    return rows


def _agreement(a: Mapping[str, Any]) -> list[str]:
    def share(k: int, n: int) -> str:
        return f"{k:,} of {n:,} ({100 * k / n:.2f}%)" if n else "none"

    window = a["window_decisions_agree"] / a["test_windows"] if a["test_windows"] else None
    met = window is not None and window >= AGREEMENT_TARGET
    return [
        f"- **Window decision** (N6: `score > default_alert_thresh`, on every LOSO test "
        f"window): the two models agree on {share(a['window_decisions_agree'], a['test_windows'])}"
        f". Target: at least {AGREEMENT_TARGET:.0%} (Task 5.6), {'met' if met else 'NOT met'}.",
        f"- **Alarm decision** (the harness's smoothed score above the fold's threshold, same "
        f"windows): {share(a['smoothed_decisions_agree'], a['test_windows'])}.",
        f"- **Scores**: the Brevitas score, in integer units, equals the golden score on "
        f"{share(a['equal_scores'], a['scored_windows'])} scored windows (threshold and test "
        f"rows of every trained fold).",
    ]


def _exports(int8: Mapping[str, Any], fp32: Mapping[str, Any]) -> list[str]:
    exports = int8["exports"]
    counts = np.array([e["weight_counts"] for e in exports], dtype=np.float64)
    at = np.array([e["weights_at_limit"] for e in exports], dtype=np.float64) * counts
    per_layer = at.sum(axis=0) / counts.sum(axis=0)
    overall = at.sum() / counts.sum()
    shifts = np.array([e["shifts"] for e in exports])
    inputs = sorted({e["input_shift"] for e in exports})
    fp32_val = {(f["case"], f["fold"]): f["val_auc"] for f in fp32["validation"]["folds"]}
    int8_val = {(f["case"], f["fold"]): f["val_auc"] for f in int8["validation"]["folds"]}
    rows = [
        f"{len(exports)} profiles, one per trained fold, all of which unpack, validate (H4) and "
        f"match their recorded SHA-256; each is {exports[0]['words']:,} words. They are in "
        f"`{Path(exports[0]['path']).parent}/`, named `<case>_fold<i>.bin` with `i` the test "
        "block; the profile ID is the patient number × 1000 + `i`.",
        "",
        f"- **Weights at ±127**: {_pct(overall, 3)} of all exported weights; by layer "
        + ", ".join(f"{name} {_pct(v, 3)}" for name, v in zip(_LAYERS, per_layer, strict=True))
        + ". With a power-of-two scale `S_w = 2^ceil(log2 max|w|) / 128`, the largest weight "
        "maps to between 64 and 127, and only to 127 when max|w| sits just below a power of two.",
        f"- **Shifts**: s1 {shifts[:, 0].min()}–{shifts[:, 0].max()}, s2 "
        f"{shifts[:, 1].min()}–{shifts[:, 1].max()}, s3 {shifts[:, 2].min()}–"
        f"{shifts[:, 2].max()}; input shifts {', '.join(str(s) for s in inputs)}.",
        "",
        "| Patient | Fold | Profile ID | Input shift | s1 | s2 | s3 | ±127 share (conv1 / conv2 / "
        "conv3 / fc) | Alert threshold | Validation AUC (FP32 / INT8) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e in exports:
        key = (e["case"], e["fold"])
        share = " / ".join(_pct(v, 2) for v in e["weights_at_limit"])
        rows.append(
            f"| {e['case']} | {e['fold']} | {e['profile_id']} | {e['input_shift']} | "
            f"{e['shifts'][0]} | {e['shifts'][1]} | {e['shifts'][2]} | {share} | "
            f"{e['default_alert_thresh']:,} | {_fix(fp32_val.get(key), 3)} / "
            f"{_fix(int8_val.get(key), 3)} |"
        )
    return rows
