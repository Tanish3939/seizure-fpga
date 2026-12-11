"""The Phase 6 report: ``reports/phase6_personalization.md`` and its figure.

It reads ``<results>/personalize/results.json`` and every stage's ``metrics.json``, which
``seizure personalize`` wrote, checks every profile against its recorded SHA-256 and
``blob.unpack`` (which validates it), and writes:

- across patients, by stage: patients with a profile, patients above chance, and the
  median sensitivity, FPR/h, TiW and IoC;
- the personalisation curve: median IoC across patients by stage, each patient's IoC
  behind it (``reports/figures/phase6_personalization_curve.png``);
- the per-patient table of Task 6's deliverable: sensitivity, FPR/h, TiW, IoC and p of
  every stage;
- what each stage used: input shifts, thresholds and their sources, carried stages and
  the missing references;
- the cross-patient base models.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from seizure.config import Config, hash_matches
from seizure.eval.report import NOT_A_DEVICE, _fix, _num, _p, _pct, write_report
from seizure.golden.blob import BlobError, ProfileError, unpack
from seizure.personalize.pipeline import (
    RESULTS_FILE,
    PersonalizeError,
    patient_result,
    run_dir,
    stage_dir,
)

__all__ = [
    "DEFAULT_REPORT",
    "FIGURE_FILE",
    "check_profiles",
    "load_run",
    "render_personalize_report",
    "run_personalize_report",
    "write_curve_figure",
]

DEFAULT_REPORT = Path("reports/phase6_personalization.md")
FIGURE_FILE = Path("figures") / "phase6_personalization_curve.png"


def _stage_text(stage: str, protocol: Mapping[str, Any]) -> str:
    if stage == "base":
        return "Cross-patient model; nothing from the patient"
    if stage == "calibA":
        return (
            f"First {_num(protocol['calib_minutes'])} minutes, unlabelled: input shift, "
            "AdaBN, post-training quantisation, threshold"
        )
    if stage == "ps":
        return "Patient-specific model on every block before the test blocks"
    k = int(stage.removeprefix("ftB"))
    layers = ", ".join(protocol["finetune_layers"])
    return f"Fine-tuned ({layers}) on the labelled blocks up to seizure {k}"


def _epochs(n: int) -> str:
    return f"{n} epoch" if n == 1 else f"{n} epochs"


def _threshold(value: float) -> str:
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.4g}"


def load_run(cfg: Config) -> tuple[dict[str, Any], dict[str, dict[str, dict[str, Any]]]]:
    """The run's results and every stage's metrics, checked against the config."""
    path = run_dir(cfg) / RESULTS_FILE
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PersonalizeError(
            f"no personalisation results at {path} ({exc}); run `seizure personalize` first"
        ) from exc
    # Phase 6 recorded the hash before Phase 8 added hw.impl_strategy (D63, D82).
    if not hash_matches(results.get("config_sha256"), cfg):
        raise PersonalizeError(f"{path} was written with another config than this one")
    metrics: dict[str, dict[str, dict[str, Any]]] = {}
    for case in results["cases"]:
        metrics[case] = {}
        for stage in results["run"]["stages"]:
            folder = stage_dir(cfg, case, stage)
            try:
                metrics[case][stage] = json.loads(
                    (folder / "metrics.json").read_text(encoding="utf-8")
                )
            except (OSError, ValueError) as exc:
                raise PersonalizeError(f"no metrics for {case} {stage} in {folder}: {exc}") from exc
    return results, metrics


def check_profiles(cfg: Config, metrics: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> int:
    """Unpack (and so validate) every stage's profile and check its recorded SHA-256;
    returns how many there are."""
    problems, count = [], 0
    for case, stages in metrics.items():
        for stage, m in stages.items():
            if m.get("missing"):
                continue
            path = stage_dir(cfg, case, stage) / "profile.bin"
            try:
                blob = path.read_bytes()
                profile = unpack(blob)
            except (OSError, BlobError, ProfileError) as exc:
                problems.append(f"{case} {stage}: {exc}")
                continue
            if hashlib.sha256(blob).hexdigest() != m["profile"]["sha256"]:
                problems.append(f"{case} {stage}: {path} differs from the one recorded")
            elif profile.profile_id != m["profile"]["profile_id"]:
                problems.append(f"{case} {stage}: profile ID {profile.profile_id} not recorded")
            else:
                count += 1
    if problems:
        raise PersonalizeError("bad profiles:\n  " + "\n  ".join(problems))
    return count


def run_personalize_report(cfg: Config, report_path: Path = DEFAULT_REPORT) -> dict[str, Any]:
    """Write the Phase 6 report and its figure; return the run's results."""
    results, metrics = load_run(cfg)
    n_profiles = check_profiles(cfg, metrics)
    report_path = Path(report_path)
    figure = report_path.parent / FIGURE_FILE
    write_curve_figure(figure, results)
    write_report(report_path, render_personalize_report(results, metrics, n_profiles))
    return results


# ------------------------------------------------------------------------ the figure


def _ioc_table(results: Mapping[str, Any]) -> tuple[list[str], dict[str, list[float]]]:
    stages = list(results["run"]["stages"])
    table = {
        case: [
            math.nan if "result" not in row[s] else float(row[s]["result"]["ioc"]) for s in stages
        ]
        for case, row in results["patients"].items()
    }
    return stages, table


def write_curve_figure(path: Path, results: Mapping[str, Any]) -> None:
    """Median IoC across patients by stage (the personalisation curve), with each
    patient's IoC as a thin line behind it."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stages, table = _ioc_table(results)
    ink, ink2, grid_ink, context = "#191919", "#666666", "#e6e6e6", "#c4c4c4"
    blue = "#257de0"  # categorical slot 1 (light mode)
    x = np.arange(len(stages))
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=120)
    ax.grid(True, axis="y", color=grid_ink, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=ink2, labelsize=9)
    ax.axhline(0.0, color="#9e9e9e", linewidth=1.0, linestyle=(0, (3, 3)))
    for values in table.values():
        ax.plot(x, values, color=context, linewidth=1.0, zorder=1)
    medians = [
        float(np.median(col)) if col.size else math.nan
        for col in (np.asarray([v[i] for v in table.values() if not math.isnan(v[i])]) for i in x)
    ]
    counts = [sum(1 for v in table.values() if not math.isnan(v[i])) for i in x]
    ax.plot(x, medians, color=blue, linewidth=2.0, zorder=3)
    ax.scatter(x, medians, s=46, color=blue, edgecolors="white", linewidths=2.0, zorder=4)
    for xi, m in zip(x, medians, strict=True):
        if not math.isnan(m):
            ax.annotate(
                f"{m:+.3f}",
                (xi, m),
                textcoords="offset points",
                xytext=(0, 9),
                ha="center",
                fontsize=9,
                color=ink,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}\n(n = {n})" for s, n in zip(stages, counts, strict=True)], color=ink)
    ax.set_xlim(-0.3, len(stages) - 0.7)
    values = [v for row in table.values() for v in row if not math.isnan(v)]
    low, high = min([0.0, *values]), max([0.0, *values])
    pad = max(0.05 * (high - low), 0.02)
    ax.set_ylim(low - pad, high + 3 * pad)  # room for the median labels
    ax.set_ylabel("IoC (sensitivity − chance sensitivity)", color=ink, fontsize=10)
    ax.set_title(
        "Median IoC across patients by stage; grey lines are single patients",
        color=ink,
        fontsize=10,
        loc="left",
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


# ------------------------------------------------------------------------ the report


def render_personalize_report(
    results: Mapping[str, Any],
    metrics: Mapping[str, Mapping[str, Mapping[str, Any]]],
    n_profiles: int,
) -> str:
    """The Phase 6 report as Markdown."""
    stages = list(results["run"]["stages"])
    protocol = results["protocol"]
    run = results["run"]
    alpha = protocol["alpha"]
    cases = list(results["cases"])
    missing = [(c, s) for c in cases for s in stages if "missing" in results["patients"][c][s]]
    carried = [
        (c, s, results["patients"][c][s]["carried_from"])
        for c in cases
        for s in stages
        if results["patients"][c][s].get("carried_from")
    ]
    lines = [
        "# Phase 6: personalisation",
        "",
        f"{NOT_A_DEVICE} Generated by `seizure personalize` (`make personalize`) from "
        f"`results.json` and the stage metrics; config SHA-256 `{run['config_sha256'][:12]}`, "
        f"git commit `{str(results['git_commit'])[:7]}`, generated {results['generated_utc']}.",
        "",
        f"{run['variant']} on {run['n_channels']} channels, {len(cases)} patients. Every "
        "score below comes from the golden integer model running the stage's profile, and "
        f"every profile ({n_profiles} in all) unpacks and validates (H4). The stages adapt "
        "one patient's model with more and more of their own data; all are scored on the "
        f"same test blocks, those from block {protocol['test_blocks_from']} on (after the "
        f"patient's leading seizure {protocol['test_blocks_from']}), which come after "
        "everything any stage used.",
        "",
        "## Method",
        "",
        "| Stage | Uses from the patient |",
        "|---|---|",
        *[f"| `{s}` | {_stage_text(s, protocol)} |" for s in stages],
        "",
        *_method(protocol, results["base_models"]),
        "",
        "## The personalisation curve",
        "",
        f"![Median IoC by stage]({FIGURE_FILE.as_posix()})",
        "",
        *_summary_table(results, stages, alpha),
        "",
        *_notes(missing, carried),
        "## Per patient",
        "",
        "Events pooled over the patient's test blocks. TiW is the share of test time under "
        f"warning; p is Snyder's chance test (above chance when p < {_num(alpha)}).",
        "",
        *_patient_table(results, stages),
        "",
        "## What each stage used",
        "",
        *_adaptation_table(results, metrics, stages),
        "",
        "## Base models",
        "",
        *_base_table(results),
        "",
    ]
    return "\n".join(lines)


def _method(p: Mapping[str, Any], bases: Sequence[Mapping[str, Any]]) -> list[str]:
    groups = [" and ".join(b["held_out"]) for b in bases if len(b["held_out"]) > 1]
    together = f" ({'; '.join(groups)} together, R6)" if groups else ""
    return [
        f"- **Thresholds.** Alarms follow Phase 2: a {p['smooth_windows']}-window moving mean "
        f"of the scores, an alarm when it rises above the threshold, then "
        f"{p['refractory_s'] / 60:g} minutes without alarms. Every threshold aims at "
        f"{_num(p['target_fpr_per_h'])} false alarms per hour. `base` chooses it on the "
        "training patients' validation streams; `calibA` on its calibration period, where "
        "every alarm counts and, when the period allows less than one alarm, the quantile "
        "of the smoothed scores exceeded at the target rate stands in (Task 6.2); the "
        "fine-tuning stages on the latest labelled block (all labelled blocks when it holds "
        f"under {_num(p['min_val_interictal_h'])} h of interictal time); `ps` on its "
        "validation stream, as in Phase 5.",
        f"- **Stage A.** The first {_num(p['calib_minutes'])} minutes of settled recording: "
        "the input shift by Task 3.5's rule on those samples, AdaBN "
        f"({'on' if p['adabn'] else 'off'}) on the first {_num(p['adabn_minutes'])} minutes, "
        "re-folding and post-training quantisation with power-of-two scales that cover the "
        "largest activation of the calibration windows.",
        f"- **Stages B.** `{', '.join(p['finetune_layers'])}` fine-tuned from the stage-A "
        f"model in FP32 for up to {p['ft_epochs']} epochs at {_num(p['ft_lr'])} (BatchNorm "
        "statistics fixed, class-balanced sampling, early stopping on the latest labelled "
        f"block), then {_epochs(p['ft_qat_epochs'])} of QAT at {_num(p['lr_qat'])} with the "
        "activation scales fixed, keeping the best QAT epoch as Phase 5 does. A stage whose "
        "blocks hold no labelled interictal or preictal window keeps the previous stage "
        "(D62).",
        f"- **Reference `ps`.** Phase 4's recipe (up to {_epochs(p['epochs_fp32'])}) and "
        f"Phase 5's QAT ({_epochs(p['epochs_qat'])}) on the blocks before the test blocks, "
        "with the D26 validation tail. It is missing where those blocks hold no interictal "
        "window (D62).",
        f"- **Base.** One model per subject{together}, Phase 4's recipe with "
        f"{p['base_epoch_windows']:,} windows drawn per epoch, each training patient "
        "converted with its own input shift; its profile uses their median shift, "
        "activation scales from their first calibration periods and a threshold chosen on "
        "their validation streams.",
    ]


def _summary_table(results: Mapping[str, Any], stages: Sequence[str], alpha: float) -> list[str]:
    n = len(results["cases"])
    rows = [
        "| Stage | Profiles | Kept earlier stage | Above chance | Median sensitivity | "
        "Median FPR/h | Median TiW | Median IoC |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for stage in stages:
        s = results["summary"].get(stage)
        if s is None:
            rows.append(f"| `{stage}` | 0 of {n} | – | – | – | – | – | – |")
            continue
        rows.append(
            f"| `{stage}` | {s['n_profiles']} of {n} | {s['n_carried']} | "
            f"{s['n_significant']} of {s['n_patients']} | {_fix(s['median_sensitivity'], 2)} | "
            f"{_fix(s['median_fpr_per_h'], 2)} | {_pct(s['median_tiw'])} | "
            f"{s['median_ioc']:+.3f} |"
        )
    rows += [
        "",
        f"Above chance: p < {_num(alpha)} in Snyder's test. Each median is over the patients "
        "with that stage's profile.",
    ]
    return rows


def _notes(
    missing: Sequence[tuple[str, str]], carried: Sequence[tuple[str, str, str]]
) -> list[str]:
    out = []
    if carried:
        by_stage: dict[str, list[str]] = {}
        for case, stage, source in carried:
            by_stage.setdefault(f"`{stage}` keeps `{source}`", []).append(case)
        out.append(
            "Kept earlier stages (no labelled interictal window to fine-tune on): "
            + "; ".join(f"{k}: {', '.join(v)}" for k, v in by_stage.items())
            + "."
        )
        out.append("")
    if missing:
        out.append(
            "Missing: "
            + ", ".join(f"`{s}` for {c}" for c, s in missing)
            + " (no interictal windows before the test blocks to train on, D62)."
        )
        out.append("")
    return out


def _patient_table(results: Mapping[str, Any], stages: Sequence[str]) -> list[str]:
    rows = [
        "| Patient | Stage | Seizures | Predicted | Sensitivity | FPR/h | TiW | IoC | p | Note |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for case, row in results["patients"].items():
        for stage in stages:
            cell = row[stage]
            if "missing" in cell:
                rows.append(f"| {case} | `{stage}` | – | – | – | – | – | – | – | missing |")
                continue
            r = patient_result(cell["result"])
            note = f"keeps `{cell['carried_from']}`" if cell.get("carried_from") else ""
            fpr = "–" if math.isnan(r.fpr_per_h) else f"{r.fpr_per_h:.2f}"
            rows.append(
                f"| {case} | `{stage}` | {r.n_seizures} | {r.n_predicted} | "
                f"{r.sensitivity:.2f} | {fpr} | {_pct(r.tiw)} | {r.ioc:+.3f} | "
                f"{_p(r.p_value)}{' *' if r.significant else ''} | {note} |"
            )
    rows += ["", "\\* above chance."]
    return rows


def _adaptation_table(
    results: Mapping[str, Any],
    metrics: Mapping[str, Mapping[str, Mapping[str, Any]]],
    stages: Sequence[str],
) -> list[str]:
    heads = " | ".join(f"`{s}`" for s in stages)
    rows = [
        "Input shift, then the threshold (integer score units) and where it was chosen.",
        "",
        f"| Patient | {heads} |",
        "|---|" + "---|" * len(stages),
    ]
    for case in results["cases"]:
        cells = []
        for stage in stages:
            m = metrics[case][stage]
            if m.get("missing"):
                cells.append("missing")
                continue
            t = m["threshold"]
            source = "kept" if m.get("carried_from") else t["source"]
            cells.append(f"{m['profile']['input_shift']}; {_threshold(t['value'])} ({source})")
        rows.append(f"| {case} | " + " | ".join(cells) + " |")
    return rows


def _base_table(results: Mapping[str, Any]) -> list[str]:
    rows = [
        "| Fold | Held out | Training patients | Validation AUC | Epoch kept / run | "
        "Input shift | Threshold | Threshold interictal h |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for b in results["base_models"]:
        rows.append(
            f"| {b['fold']} | {', '.join(b['held_out'])} | {len(b['train_cases'])} | "
            f"{b['best_val_auc']:.4f} | {b['best_epoch']} / {b['epochs_run']} | "
            f"{b['population_input_shift']} | {_threshold(b['threshold'])} | "
            f"{b['threshold_interictal_h']:.1f} |"
        )
    return rows
