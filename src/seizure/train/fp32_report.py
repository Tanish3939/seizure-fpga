"""Variant choice and the Phase 4 report (SPEC.md, Tasks 4.4 and 4.5).

``seizure train-report`` (``make train-report``) reads the results of the training runs
(v0, v1 and v2 on 4 channels and v1 on 8 channels; one ``--run`` config each) and:

1. Chooses the variant by mean validation window AUC over the trained folds of all
   included patients, never by test results (R2). Only the runs' validation sections are
   read for this. A tie goes to fewer parameters, then fewer channels. The choice, every
   run's validation numbers and a SHA-256 of them go to ``<results>/fp32/selection.json``.
   Decision D48 fixed this rule before any model was trained.
2. Stops with exit code 4 until ``docs/decisions.md``, as committed at HEAD, records the
   choice with the first 16 hex digits of that SHA-256, and prints the entry to add.
   The decision entry therefore precedes the test tables in git history (Task 4.4).
3. Writes ``reports/phase4_fp32.md`` and ``reports/figures/phase4_training_curves.png``.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from seizure.config import Config, config_hash, load_config
from seizure.eval.report import (
    NOT_A_DEVICE,
    SCHEME_TITLES,
    _fallbacks,
    _fix,
    _num,
    _p,
    _patient_table,
    _pct,
    _signed,
    _skipped,
    json_safe,
    write_report,
    write_results,
)
from seizure.train.train_fp32 import RESULTS_DIR, run_dir

__all__ = [
    "DEFAULT_REPORT",
    "DIGEST_CHARS",
    "SELECTION_RULE",
    "CurvePanel",
    "ReportError",
    "Run",
    "choose_variant",
    "decision_entry",
    "load_run",
    "representative",
    "run_label",
    "run_train_report",
    "write_curves_figure",
]

DEFAULT_REPORT = Path("reports/phase4_fp32.md")
FIGURE_FILE = Path("figures") / "phase4_training_curves.png"
SELECTION_FILE = RESULTS_DIR / "selection.json"
#: Hex digits of the selection SHA-256 that the decision entry must quote.
DIGEST_CHARS = 16
_OPTIMIZERS = {"adamw": "AdamW", "adam": "Adam", "sgd": "SGD"}
_PANEL_COUNT = {1: "One patient", 2: "Two patients", 3: "Three patients"}
SELECTION_RULE = (
    "highest mean validation window AUC over the trained folds of all included patients "
    "(each fold's best epoch); a tie goes to fewer parameters, then fewer channels"
)


class ReportError(RuntimeError):
    """The runs cannot be compared or reported."""


@dataclass(frozen=True)
class Run:
    label: str
    config_path: str
    cfg: Config
    results_path: Path
    results: dict[str, Any]


@dataclass(frozen=True)
class CurvePanel:
    case: str
    fold: str
    role: str  # "highest", "median" or "lowest" mean validation AUC
    patient_auc: float
    best_epoch: int
    history: tuple[Mapping[str, float], ...]


def run_label(variant: str, n_channels: int) -> str:
    return f"{variant}, {n_channels} channels"


def load_run(config_path: str | Path, overrides: Sequence[str] = ()) -> Run:
    """A training run's results, checked against the config that should have made them."""
    cfg = load_config(config_path, overrides)
    path = run_dir(cfg) / "results.json"
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReportError(
            f"no training results at {path} ({exc}); run `seizure train --config "
            f"{config_path}` (make train CONFIG={config_path}) first"
        ) from exc
    if results.get("config_sha256") != config_hash(cfg):
        raise ReportError(f"{path} was written with another config than {config_path}")
    label = run_label(results["run"]["variant"], results["run"]["n_channels"])
    return Run(label, str(config_path), cfg, path, results)


# ----------------------------------------------------------------- the choice (R2)


def choose_variant(runs: Sequence[Run]) -> dict[str, Any]:
    """The pre-registered choice (D48), from the runs' validation sections only."""
    if not runs:
        raise ReportError("no runs to choose from")
    labels = [r.label for r in runs]
    if len(set(labels)) != len(labels):
        raise ReportError(f"two runs share a variant and channel count: {labels}")
    folds = {r.label: _trained_folds(r) for r in runs}
    first = folds[runs[0].label]
    for label, own in folds.items():
        if own != first:
            raise ReportError(
                f"{label} trained other folds than {runs[0].label}; runs are compared on the "
                "same folds only"
            )
    commits = {r.results["git_commit"] for r in runs}
    if len(commits) != 1:
        raise ReportError(f"the runs come from different git commits: {sorted(commits)}")
    entries = []
    for r in runs:
        v, arch = r.results["validation"], r.results["run"]["arch"]
        entries.append(
            {
                "run": r.label,
                "config_sha256": r.results["config_sha256"],
                "git_commit": r.results["git_commit"],
                "variant": arch["variant"],
                "n_channels": arch["n_channels"],
                "parameters": arch["parameters"],
                "macs": arch["macs"],
                "receptive_field": arch["receptive_field"],
                "n_folds": v["n_folds"],
                "mean_val_auc": v["mean_auc"],
            }
        )
    chosen = max(entries, key=lambda e: (e["mean_val_auc"], -e["parameters"], -e["n_channels"]))
    body = {"rule": SELECTION_RULE, "runs": entries, "chosen": chosen["run"]}
    canonical = json.dumps(json_safe(body), sort_keys=True, separators=(",", ":"))
    return {**body, "sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest()}


def _trained_folds(run: Run) -> set[tuple[str, str]]:
    return {(f["case"], f["fold"]) for f in run.results["validation"]["folds"]}


def decision_entry(selection: Mapping[str, Any]) -> str:
    """Text for docs/decisions.md that records the choice; it quotes the SHA-256."""
    digest = selection["sha256"][:DIGEST_CHARS]
    rows = [
        "| Run | Parameters | Trained folds | Mean validation window AUC |",
        "|---|---:|---:|---:|",
    ]
    for e in selection["runs"]:
        mark = " (chosen)" if e["run"] == selection["chosen"] else ""
        rows.append(
            f"| {e['run']}{mark} | {e['parameters']:,} | {e['n_folds']} | {e['mean_val_auc']:.4f} |"
        )
    return "\n".join(
        [
            f"Chosen variant: **{selection['chosen']}**, by the rule of D48 ({SELECTION_RULE}).",
            "",
            *rows,
            "",
            f"Selection sha256 `{digest}` (`seizure train-report`, git commit "
            f"`{selection['runs'][0]['git_commit']}`). No test result was read to make this "
            "choice.",
        ]
    )


def committed_decisions() -> str:
    """``docs/decisions.md`` as committed at HEAD, or "" outside a git checkout."""
    try:
        return subprocess.run(
            ["git", "show", "HEAD:docs/decisions.md"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return ""


def decision_commit(digest: str) -> str | None:
    """The commit that first recorded ``digest`` in docs/decisions.md, if git knows it."""
    try:
        out = subprocess.run(
            ["git", "log", "--format=%h", "-S", digest, "--", "docs/decisions.md"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        return None
    return out[-1] if out else None


# --------------------------------------------------------------------------- the run


def run_train_report(
    base: Config,
    run_configs: Sequence[str | Path],
    overrides: Sequence[str] = (),
    *,
    report_path: Path = DEFAULT_REPORT,
    decisions: Callable[[], str] = committed_decisions,
    commit_of: Callable[[str], str | None] = decision_commit,
) -> tuple[bool, dict[str, Any]]:
    """Choose the variant; write the report once the choice is committed.

    Returns ``(written, selection)``: ``written`` is False while ``docs/decisions.md`` at
    HEAD does not yet quote the selection's SHA-256.
    """
    runs = [load_run(path, overrides) for path in run_configs]
    selection = choose_variant(runs)
    write_results(Path(base.paths.results) / SELECTION_FILE, selection)
    digest = selection["sha256"][:DIGEST_CHARS]
    if digest not in decisions():
        return False, selection
    chosen = next(r for r in runs if r.label == selection["chosen"])
    baseline_path = Path(base.paths.results) / "baseline" / "results.json"
    try:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReportError(
            f"no baseline results at {baseline_path} ({exc}); run `seizure baseline` first"
        ) from exc
    panels = representative(chosen)
    figure = Path(report_path).parent / FIGURE_FILE
    write_curves_figure(figure, panels)
    text = render_fp32_report(
        selection, runs, chosen, baseline, str(baseline_path), panels, commit_of(digest)
    )
    write_report(Path(report_path), text)
    return True, selection


def representative(run: Run) -> list[CurvePanel]:
    """Three patients of ``run`` by mean validation AUC: the highest, the median (the
    ⌈n/2⌉-th highest) and the lowest; for each, the fold whose validation AUC is the
    patient's median in the same sense (D48)."""
    per_patient = run.results["validation"]["per_patient_mean_auc"]
    ordered = sorted(per_patient.items(), key=lambda kv: (-kv[1], kv[0]))
    if not ordered:
        raise ReportError(f"{run.label}: no trained folds")
    picks = [("highest", ordered[0]), ("median", ordered[(len(ordered) - 1) // 2])]
    picks.append(("lowest", ordered[-1]))
    seen: set[str] = set()
    panels = []
    blocks = {(f["case"], f["fold"]): f["test_block"] for f in run.results["folds"]}
    for role, (case, auc) in picks:
        if case in seen:
            continue
        seen.add(case)
        folds = sorted(
            (f for f in run.results["validation"]["folds"] if f["case"] == case),
            key=lambda f: (-f["val_auc"], f["fold"]),
        )
        fold = folds[(len(folds) - 1) // 2]
        path = run_dir(run.cfg) / case / f"fold_{blocks[(case, fold['fold'])]}" / "metrics.json"
        metrics = json.loads(path.read_text(encoding="utf-8"))
        panels.append(
            CurvePanel(
                case=case,
                fold=fold["fold"],
                role=role,
                patient_auc=float(auc),
                best_epoch=int(metrics["best_epoch"]),
                history=tuple(metrics["history"]),
            )
        )
    return panels


# ------------------------------------------------------------------------ the figure


def write_curves_figure(path: Path, panels: Sequence[CurvePanel]) -> None:
    """One row per patient: training and validation loss, and validation window AUC, by
    epoch, with the kept (best) epoch marked."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    blue, orange = "#257de0", "#f47230"  # categorical slots 1 and 2 (light mode)
    ink, ink2, grid_ink = "#191919", "#666666", "#e6e6e6"
    fig, axes = plt.subplots(
        len(panels),
        2,
        figsize=(9.0, 2.7 * len(panels) + 0.6),
        dpi=110,
        squeeze=False,
        gridspec_kw={"hspace": 0.75, "wspace": 0.28},
    )
    for row, panel in zip(axes, panels, strict=True):
        epochs = [h["epoch"] for h in panel.history]
        loss_ax, auc_ax = row
        for ax in row:
            ax.grid(True, color=grid_ink, linewidth=0.8)
            ax.tick_params(colors=ink2, labelsize=9)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#bdbdbd")
            ax.axvline(panel.best_epoch, color="#9e9e9e", linewidth=1.0, linestyle=(0, (2, 2)))
            ax.set_xlabel("Epoch", color=ink, fontsize=10)
            ax.set_xlim(0.5, max(epochs) + 0.5)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        loss_ax.plot(
            epochs,
            [h["train_loss"] for h in panel.history],
            color=blue,
            linewidth=1.8,
            label="Training (augmented, class-balanced)",
        )
        loss_ax.plot(
            epochs,
            [h["val_loss"] for h in panel.history],
            color=orange,
            linewidth=1.8,
            linestyle=(0, (4, 3)),
            label="Validation",
        )
        loss_ax.set_ylabel("Cross-entropy", color=ink, fontsize=10)
        loss_ax.set_ylim(bottom=0)
        loss_ax.legend(frameon=False, fontsize=8, loc="best", labelcolor=ink)
        loss_ax.set_title(
            f"{panel.case} {panel.fold}: {panel.role} mean validation AUC "
            f"({panel.patient_auc:.3f})",
            color=ink,
            fontsize=10,
            loc="left",
        )
        aucs = [h["val_auc"] for h in panel.history]
        kept_auc = next(h["val_auc"] for h in panel.history if h["epoch"] == panel.best_epoch)
        auc_ax.plot(epochs, aucs, color=ink, linewidth=1.8)
        auc_ax.set_ylabel("Validation window AUC", color=ink, fontsize=10)
        low = min(0.5, min(aucs) - 0.02)
        auc_ax.set_ylim(low, 1.0)
        auc_ax.set_title(
            f"Kept epoch {panel.best_epoch} (AUC {kept_auc:.3f})",
            color=ink,
            fontsize=10,
            loc="left",
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


# ------------------------------------------------------------------------ the report


def render_fp32_report(
    selection: Mapping[str, Any],
    runs: Sequence[Run],
    chosen: Run,
    baseline: Mapping[str, Any],
    baseline_path: str,
    panels: Sequence[CurvePanel],
    decision_commit_hash: str | None,
) -> str:
    """``reports/phase4_fp32.md``: every number is read from the results files."""
    r = json_safe(chosen.results)
    p = r["protocol"]
    t = p["training"]
    digest = selection["sha256"][:DIGEST_CHARS]
    where = (
        f"in commit `{decision_commit_hash}`" if decision_commit_hash else "in an earlier commit"
    )
    lines = [
        "# Phase 4: floating-point CNN training",
        "",
        f"{NOT_A_DEVICE} These numbers describe small networks trained and tested on "
        "recorded EEG. They make no claim about predicting seizures for patients.",
        "",
        "Generated by `seizure train-report` (`make train-report`) from the results of "
        "`seizure train` (`make train`), one run per variant:",
        "",
        *[
            f"- {run.label}: `{run.results_path}` (config `{run.config_path}`, sha256 "
            f"`{run.results['config_sha256'][:12]}`, git commit `{run.results['git_commit']}`, "
            f"{run.results['generated_utc']})"
            for run in runs
        ],
        "",
        f"The Phase 2 baseline comes from `{baseline_path}` (git commit "
        f"`{baseline['git_commit']}`). Every number below is read from these files. No "
        "minimum accuracy is required in this phase; the numbers are reported as they are.",
        "",
        "## Training protocol",
        "",
        *_protocol(p, t, r),
        "",
        "## Variant choice (Task 4.4)",
        "",
        f"The rule, fixed in decision D48 before any model was trained: {SELECTION_RULE}. "
        "Only validation windows enter it (R2). The choice and the numbers below were "
        f"recorded in `docs/decisions.md` (D49) {where}, before this report and its test "
        f"tables were generated. Selection sha256 `{digest}`.",
        "",
        *_selection_table(selection),
        "",
        "## Variant ablation on the test blocks",
        "",
        "Reported for every variant for transparency; the test results played no part in "
        "the choice. Medians are across patients; a patient is above chance when the "
        f"pooled p < {_num(p['alpha'])} (Snyder et al. 2008). Window AUC is secondary (R4).",
        "",
        *_ablation_table(runs, selection["chosen"], p),
        "",
        f"## {chosen.label} against the band-power baseline, per patient",
        "",
        "Leave-one-seizure-out, test blocks pooled per patient. Both models run through the "
        "same harness on the same settled windows; the baseline numbers are those of the "
        "Phase 2 re-run on settled windows (decision D38).",
        "",
        *_baseline_comparison(r, baseline, p),
        "",
    ]
    for scheme in ("loso", "chronological"):
        lines += [f"## {chosen.label}: {SCHEME_TITLES[scheme].lower()}", ""]
        lines += _patient_table(r["patients"].get(scheme, []))
        lines.append("")
    lines += [
        "## Training curves (Task 4.5)",
        "",
        f"![Training curves](figures/{FIGURE_FILE.name})",
        "",
        f"{_PANEL_COUNT.get(len(panels), str(len(panels)))} of {chosen.label}, picked by "
        "mean validation AUC across their folds (the rule of D48): the highest, the median "
        "and the lowest. For each, the fold whose "
        "validation AUC is that patient's median. Training loss is measured on the augmented, "
        "class-balanced draws; validation loss on the validation windows as they are. The "
        "dotted line marks the kept epoch; training stopped "
        f"{_epochs(t['early_stop_patience'])} without improvement later, or at the epoch "
        "limit.",
        "",
        "| Patient | Role | Mean validation AUC | Fold | Epochs run | Kept epoch |",
        "|---|---|---:|---|---:|---:|",
        *[
            f"| {c.case} | {c.role} | {c.patient_auc:.3f} | {c.fold} | {len(c.history)} | "
            f"{c.best_epoch} |"
            for c in panels
        ],
        "",
        f"## {chosen.label}: training and test events per fold",
        "",
        *_fold_table(r["folds"]),
        "",
        "## Skipped folds (decision D28)",
        "",
        *_skipped(r["skipped"]),
        "",
        "## Thresholds chosen on training-fold interictal scores (Task 2.1)",
        "",
        "For these folds the validation stream holds too little interictal time, so the "
        "threshold comes from the fold's training-fold stream, as in Phase 2. The CNN has "
        "trained on many of those windows, so its scores there are likely lower than on unseen "
        "data, and the threshold with them; expect more false alarms on these test blocks.",
        "",
        *_fallbacks(r["folds"], p),
    ]
    return "\n".join(lines) + "\n"


def _epochs(n: int) -> str:
    return f"{n} epoch" if n == 1 else f"{n} epochs"


def _protocol(p: Mapping[str, Any], t: Mapping[str, Any], r: Mapping[str, Any]) -> list[str]:
    smooth_s = p["smooth_windows"] * p["eval_hop_s"]
    lo, hi = t["amplitude_scale"]
    n_fallback = sum(f["threshold_source"] == "training" for f in r["folds"])
    return [
        "- **Inputs.** Every window is cut from the filtered int16 cache of the golden filter "
        "(R9) and becomes x8 exactly as N4 does on the board, with each fold's input shift "
        "(Task 3.5). Values stay integers in [-128, 127]. Windows in the first "
        f"{_num(p['settle_s'])} s of a file are left out (D38).",
        f"- **Training windows.** {_num(p['train_hop_s'])} s apart, overlapping, within the "
        f"training fold only (R1). Augmentation: amplitude × U[{_num(lo)}, {_num(hi)}] per "
        "window before the shift and saturation, and the start moved by up to "
        f"{t['time_shift_samples']} samples, only toward a neighbouring training window of "
        "the same label (decision D46).",
        "- **Network.** SeizureNet1D: three Conv1d → BatchNorm → ReLU (→ MaxPool) blocks, "
        "a global average over time and Linear(32, 2); the score is z1 − z0 (Task 4.2, N9).",
        f"- **Optimisation.** {_OPTIMIZERS.get(t['optimizer'], t['optimizer'])}, learning "
        f"rate {_num(t['lr'])}, weight "
        f"decay {_num(t['weight_decay'])}, batches of {t['batch_size']}, cross-entropy. A "
        "weighted sampler draws both classes equally often; each epoch draws as many windows "
        "as the training set holds (D45). Up to "
        f"{_epochs(t['max_epochs'])}; training stops after "
        f"{_epochs(t['early_stop_patience'])} without a better validation window AUC and "
        "keeps the best epoch.",
        "- **Determinism.** CPU, one thread, `torch.use_deterministic_algorithms(True)`, "
        "torch " + str(t["torch"]) + ". Python, NumPy and torch are seeded per fold from the "
        "config seed, the case and the fold (R12).",
        "- **Evaluation.** The Phase 2 harness, unchanged: one score per "
        f"{_num(p['eval_hop_s'])} s window, averaged over {p['smooth_windows']} windows "
        f"({_num(smooth_s)} s); the threshold is chosen per fold on validation data only "
        f"(target {_num(p['target_fpr_per_h'])} false alarms per interictal hour; "
        f"{n_fallback} {'fold uses' if n_fallback == 1 else 'folds use'} the training-fold "
        f"fallback, listed below); SPH {p['sph_min']} min, SOP {p['sop_min']} min, "
        f"refractory {_num(p['refractory_s'] / 60)} min. The chronological fold is the last "
        "LOSO fold, so it reuses that fold's model (decision D47).",
    ]


def _selection_table(selection: Mapping[str, Any]) -> list[str]:
    rows = [
        "| Run | Parameters | MACs per window | Receptive field | Trained folds | "
        "Mean validation window AUC | Chosen |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for e in selection["runs"]:
        rows.append(
            f"| {e['run']} | {e['parameters']:,} | {e['macs']:,} | "
            f"{e['receptive_field']} samples | {e['n_folds']} | {e['mean_val_auc']:.4f} | "
            f"{'yes' if e['run'] == selection['chosen'] else ''} |"
        )
    return rows


def _ablation_table(runs: Sequence[Run], chosen: str, p: Mapping[str, Any]) -> list[str]:
    alpha = _num(p["alpha"])
    rows = [
        f"| Run | Scheme | Patients | Above chance (p < {alpha}) | Median sensitivity | "
        "Median FPR/h | Median TiW | Median IoC | Median window AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in runs:
        res = json_safe(run.results)
        name = f"{run.label} (chosen)" if run.label == chosen else run.label
        for scheme in ("loso", "chronological"):
            s = res["summary"].get(scheme)
            if s is None:
                continue
            iocs = [q["ioc"] for q in res["patients"][scheme] if q["ioc"] is not None]
            fpr = _fix(s["median_fpr_per_h"], 2)
            if s["n_without_interictal"]:
                fpr += f" ({s['n_without_interictal']} without interictal test time)"
            rows.append(
                f"| {name} | {scheme} | {s['n_patients']} | {s['n_significant']} | "
                f"{_fix(s['median_sensitivity'], 2)} | {fpr} | {_pct(s['median_tiw'])} | "
                f"{_signed(float(np.median(iocs)) if iocs else None)} | "
                f"{_fix(s['median_window_auc'], 3)} |"
            )
    return rows


def _baseline_comparison(
    r: Mapping[str, Any], baseline: Mapping[str, Any], p: Mapping[str, Any]
) -> list[str]:
    base = {q["case"]: q for q in json_safe(baseline)["patients"].get("loso", [])}
    rows = [
        "| Case | Seizures | Baseline predicted | Baseline FPR/h | Baseline TiW | Baseline p | "
        "CNN predicted | CNN FPR/h | CNN TiW | CNN IoC | CNN p | CNN above chance |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for q in r["patients"].get("loso", []):
        b = base.get(q["case"])
        if b is None:
            bcols = "– | – | – | –"
        else:
            bcols = (
                f"{b['n_predicted']} | {_fix(b['fpr_per_h'], 2)} | {_pct(b['tiw'])} | "
                f"{_p(b['p_value'])}"
            )
        rows.append(
            f"| {q['case']} | {q['n_seizures']} | {bcols} | {q['n_predicted']} | "
            f"{_fix(q['fpr_per_h'], 2)} | {_pct(q['tiw'])} | {_signed(q['ioc'])} | "
            f"{_p(q['p_value'])} | {'yes' if q['significant'] else 'no'} |"
        )
    cnn = r["summary"].get("loso")
    bsum = json_safe(baseline)["summary"].get("loso")
    if cnn and bsum:
        rows += [
            "",
            f"Above chance: CNN {cnn['n_significant']} of {cnn['n_patients']} patients, baseline "
            f"{bsum['n_significant']} of {bsum['n_patients']}. Median sensitivity "
            f"{_fix(cnn['median_sensitivity'], 2)} against {_fix(bsum['median_sensitivity'], 2)}; "
            f"median FPR/h {_fix(cnn['median_fpr_per_h'], 2)} against "
            f"{_fix(bsum['median_fpr_per_h'], 2)}; median TiW {_pct(cnn['median_tiw'])} against "
            f"{_pct(bsum['median_tiw'])}.",
        ]
    return rows


def _fold_table(folds: Sequence[Mapping[str, Any]]) -> list[str]:
    rows = [
        "Validation columns describe training; the rest describe the test block. A fold "
        "evaluated with another fold's model names it under Trained as.",
        "",
        "| Case | Fold | Trained as | Input shift | Training windows (pre / inter) | Epochs | "
        "Kept epoch | Validation AUC | Threshold | Chosen on | Alarms | Predicted | "
        "False alarms | Interictal h | TiW |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for f in folds:
        trained_as = "" if f["trained_as"] == f["fold"] else f["trained_as"]
        rows.append(
            f"| {f['case']} | {f['fold']} | {trained_as} | {f['input_shift']} | "
            f"{f['train_preictal']:,} / {f['train_interictal']:,} | {f['epochs_run']} | "
            f"{f['best_epoch']} | {f['val_auc']:.3f} | {_threshold(f['threshold'])} | "
            f"{f['threshold_source']} | {len(f['alarm_times'])} | "
            f"{f['n_predicted']}/{f['n_seizures']} | {f['false_alarms']} | "
            f"{_fix(f['interictal_h'], 1)} | {_pct(f['tiw'])} |"
        )
    return rows


def _threshold(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "–"
    return f"{value:.4g}"
