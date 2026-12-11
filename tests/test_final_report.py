"""The final report (SPEC.md, Task 10.5): every number in it is traced to a results file.

``untraced`` is the spec's check: each number a reader sees must be one the report script
read from a results file, and each source in the trace must still give that number.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from seizure.config import Config, load_config
from seizure.energy import BOARD_LABEL, VIVADO_LABEL
from seizure.eval.report import NOT_A_DEVICE
from seizure.final_report import (
    ReportError,
    fmt_value,
    numbers_in,
    resolve,
    run_final_report,
    trace_path,
)

SECTIONS = (
    "Summary",
    "Data and inclusion",
    "Methods",
    "Results",
    "Hardware",
    "Bit-exactness",
    "Limitations",
    "Reproduction",
)
CASES = ("chb01", "chb02", "chb03")
STAGES = ("base", "calibA", "ftB1", "ftB2", "ps")


def untraced(text: str, trace: dict[str, Any], roots: dict[str, Path]) -> list[str]:
    """Numbers in ``text`` with no source, and sources that no longer give their number."""
    cache: dict[str, Any] = {}

    def load(key: str) -> Any:
        if key not in cache:
            root, rel = key.split(":", 1)
            assert root in roots, key
            cache[key] = json.loads((roots[root] / rel).read_text(encoding="utf-8"))
        return cache[key]

    problems = []
    for record in trace["numbers"]:
        value = resolve(record["source"], load)
        if record["fmt"] == "text":
            ok = record["text"] in numbers_in(str(value))
        else:
            ok = fmt_value(value, record["fmt"]) == record["text"]
        if not ok:
            problems.append(f"{record['text']} no longer comes from {record['source']}")
    left = Counter(numbers_in(text)) - Counter(r["text"] for r in trace["numbers"])
    problems += [f"{token} has no source" for token in sorted(left.elements())]
    return problems


# ------------------------------------------------------------------- number handling


@pytest.mark.parametrize(
    ("text", "numbers"),
    [
        (
            "16 of 24 cases, 0.47 and -0.02; 47.5% at p < 0.05",
            ["16", "24", "0.47", "-0.02", "47.5", "0.05"],
        ),
        ("1,331,586 of 1,331,586 windows; 2.1e-05", ["1,331,586", "1,331,586", "2.1e-05"]),
        ("chb01 PN12 w8a8 ftB1 INT8 C99 R15 D28 SHA-256 x86-64 PYNQ-Z2 1-D", []),
        ("Phase 5 and Tasks 10.4–10.5; on 2026-12-11 at 08:34:38, version 1.0.0", []),
        ("`make report CONFIG=a/b8.yaml` ```\n make 42\n``` ![a](figures/f1.png)", []),
        ("the gap ends at 19.29.29 (seizure 3).", ["3"]),
    ],
)
def test_the_numbers_a_reader_sees(text: str, numbers: list[str]) -> None:
    assert numbers_in(text) == numbers


@pytest.mark.parametrize(
    ("value", "fmt", "text"),
    [
        (16, "int", "16"),
        (16.0, "int", "16"),
        (2678950, "thou", "2,678,950"),
        (0.4666, "f2", "0.47"),
        (0.4666, "pct1", "46.7"),
        (2.123e-05, "g3", "2.12e-05"),
        (-0.0018, "f2", "-0.00"),
    ],
)
def test_formats(value: float, fmt: str, text: str) -> None:
    assert fmt_value(value, fmt) == text


@pytest.mark.parametrize(("value", "fmt"), [(1.5, "int"), (True, "f2"), ("1", "f2"), (1.0, "f9")])
def test_bad_values_and_formats_are_refused(value: Any, fmt: str) -> None:
    with pytest.raises(ReportError):
        fmt_value(value, fmt)


# --------------------------------------------------------------- synthetic results


def write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")


PROV = {
    "config_sha256": "ab" * 32,
    "git_commit": "c0ffee123456",
    "seed": 1234,
    "generated_utc": "2026-12-11T00:00:00+00:00",
}


def patient_result(case: str, scheme: str, rng: np.random.Generator) -> dict[str, Any]:
    return {
        "case": case,
        "scheme": scheme,
        "n_folds": 2,
        "n_seizures": 3,
        "n_predicted": int(rng.integers(0, 4)),
        "sensitivity": float(rng.random()),
        "false_alarms": int(rng.integers(0, 9)),
        "interictal_h": 10.5,
        "fpr_per_h": float(rng.random()),
        "test_h": 20.25,
        "tiw": float(rng.random()),
        "chance_sensitivity": 0.2,
        "ioc": float(rng.random() - 0.5),
        "p_value": float(rng.random()) ** 3,
        "significant": bool(rng.random() < 0.5),
        "window_auc": float(rng.random()),
        "surrogate_p": None,
    }


def summary(scheme: str, rng: np.random.Generator, **extra: Any) -> dict[str, Any]:
    return {
        "scheme": scheme,
        "n_patients": len(CASES),
        "n_significant": int(rng.integers(0, 4)),
        "alpha": 0.05,
        "median_sensitivity": float(rng.random()),
        "median_fpr_per_h": float(rng.random()),
        "median_tiw": float(rng.random()),
        "median_window_auc": float(rng.random()),
        "n_without_interictal": 0,
        **extra,
    }


def model_results(rng: np.random.Generator, **extra: Any) -> dict[str, Any]:
    return {
        **PROV,
        "run": {"variant": "v1", "n_channels": 4, "weight_bits": 8, "act_bits": 8},
        "protocol": {
            "eval_hop_s": 2.0,
            "train_hop_s": 1.0,
            "smooth_windows": 30,
            "target_fpr_per_h": 0.15,
            "refractory_s": 1800.0,
            "sph_min": 5,
            "sop_min": 25,
            "chance_test": "snyder",
            "alpha": 0.05,
            "training": {"torch": "2.15.0"},
        },
        "summary": {s: summary(s, rng) for s in ("loso", "chronological")},
        "patients": {
            s: [patient_result(c, s, rng) for c in CASES] for s in ("loso", "chronological")
        },
        "skipped": [
            {"case": "chb03", "fold": 1, "scheme": "loso", "reason": "no preictal windows"}
        ],
        **extra,
    }


def build(tmp: Path, *, full: bool = True, chosen: str = "v1, 4 channels") -> tuple[Config, Config]:
    """Both results folders with every file the report reads (``full``) or only Phase 4's."""
    rng = np.random.default_rng(10)
    run, project, processed = tmp / "run", tmp / "project", tmp / "processed"
    write(
        project / "fp32" / "selection.json",
        {
            "rule": "highest mean validation window AUC; a tie goes to fewer parameters",
            "runs": [
                {
                    "run": "v1, 4 channels",
                    "variant": "v1",
                    "n_channels": 4,
                    "parameters": 6226,
                    "macs": 376896,
                    "receptive_field": 65,
                    "n_folds": 79,
                    "mean_val_auc": 0.7573,
                },
                {
                    "run": "v1, 8 channels",
                    "variant": "v1",
                    "n_channels": 8,
                    "parameters": 7250,
                    "macs": 441344,
                    "receptive_field": 65,
                    "n_folds": 79,
                    "mean_val_auc": 0.7712,
                },
            ],
            "chosen": chosen,
            "sha256": "cd" * 32,
        },
    )
    cfg = load_config(
        Path(__file__).parents[1] / "configs" / "default.yaml",
        [f"paths.results={run}", f"paths.processed={processed}"],
    )
    project_cfg = load_config(
        Path(__file__).parents[1] / "configs" / "default.yaml", [f"paths.results={project}"]
    )
    if not full:
        return cfg, project_cfg
    write(
        processed / "cases.json",
        {
            **PROV,
            "sha256sums_sha256": "ef" * 32,
            "cases": [
                {
                    "case": c,
                    "recorded_h": 30.25 + k,
                    "n_seizures": 4 + k,
                    "n_leading": 3,
                    "n_scorable": 2 + k,
                    "interictal_h": 12.5,
                    "included": k < 2,
                    "reasons": [] if k < 2 else ["fewer than 2 scorable leading seizures (has 1)"],
                }
                for k, c in enumerate(CASES)
            ],
            "included": list(CASES[:2]),
        },
    )
    write(
        run / "filter" / "results.json",
        {
            **PROV,
            "filter": {
                "notch_hz": 60.0,
                "notch_q": 30.0,
                "bandpass_hz": [0.5, 40.0],
                "bandpass_order": 4,
                "fs": 256,
                "coef_frac_bits": 14,
                "state_bits": 40,
                "settle_s": 30.0,
            },
        },
    )
    write(run / "fp32" / "v1" / "results.json", model_results(rng))
    write(
        run / "qat" / "v1" / "w8a8" / "results.json",
        model_results(
            rng,
            agreement={
                "scored_windows": 2678950,
                "equal_scores": 2678950,
                "test_windows": 1331586,
                "window_decisions_agree": 1331586,
            },
        ),
    )
    write(run / "qat" / "v1" / "w4a4" / "results.json", model_results(rng))
    write(
        run / "personalize" / "results.json",
        {
            **PROV,
            "run": {"stages": list(STAGES)},
            "protocol": {
                "test_blocks_from": 2,
                "calib_minutes": 60.0,
                "adabn_minutes": 15.0,
                "ft_after_seizures": [1, 2],
                "finetune_layers": ["fc"],
                "ft_epochs": 20,
                "ft_lr": 0.0005,
                "ft_qat_epochs": 3,
            },
            "summary": {
                s: summary(s, rng, median_ioc=float(rng.random()), n_profiles=3, n_carried=1)
                for s in STAGES
            },
            "patients": {
                c: {s: {"result": patient_result(c, s, rng)} for s in STAGES} for c in CASES
            },
        },
    )
    write(
        run / "vectors.json",
        {
            **PROV,
            "digest_sha256": "12" * 32,
            "sets": [
                {"name": "sample", "windows": 4, "window_samples": 512},
                {"name": "chb07", "windows": 100, "window_samples": 512},
            ],
        },
    )
    write(
        run / "board" / "board_compare.json",
        {
            **PROV,
            "vector_sets": [
                {"set": "sample", "exact": 4, "compared": 4, "passed": True},
                {"set": "chb07", "exact": 100, "compared": 100, "passed": True},
            ],
            "included_patients": list(CASES[:2]),
            "patients_with_exact_stream": list(CASES[:2]),
            "patients_missing": [],
            "passed": True,
        },
    )
    rows = []
    for n, kind in ((2, "timing-only"), (4, "trained")):
        for metric, base in (
            ("ip_compute", 80.0),
            ("ip_total", 95.5),
            ("infer_end_to_end", 410.25),
            ("c_cpu", 2150.0),
            ("numpy_cpu", 98000.0),
        ):
            for stat, scale in (("median", 1.0), ("p99", 1.25)):
                rows.append(
                    {
                        "metric": metric,
                        "n_channels": n,
                        "statistic": stat,
                        "value": base * n / 4 * scale,
                        "unit": "us",
                        "profile": kind,
                    }
                )
        rows.append(
            {
                "metric": "throughput",
                "n_channels": n,
                "statistic": "value",
                "value": 2400.0 / n,
                "unit": "windows/s",
                "profile": kind,
            }
        )
        rows.append(
            {
                "metric": "realtime_margin",
                "n_channels": n,
                "statistic": "value",
                "value": 3900.5,
                "unit": "x",
                "profile": kind,
            }
        )
    write(
        run / "board" / "board_bench.json",
        {
            **PROV,
            "rows": rows,
            "clock": {"pl_mhz": 100.0},
            "machine": {"python": "3.10.4", "numpy": "1.26.4"},
            "sources": [
                {"n_channels": 2, "profile": "timing-only"},
                {"n_channels": 4, "profile": "trained"},
            ],
        },
    )
    write(
        run / "board" / "cpu_baseline.json",
        {
            **PROV,
            "passed": True,
            "sets": [
                {"set": "sample", "windows": 4, "exact": {"score": 4}},
                {"set": "chb07", "windows": 100, "exact": {"score": 100}},
            ],
        },
    )
    write(
        run / "board" / "power_manual.json",
        {
            "meter": {"model": "Inline USB meter UM34C", "resolution_w": 0.001},
            "repeat_s": 60,
            "watts": {
                "idle": [1.901, 1.905, 1.899],
                "fpga": [2.01, 2.012, 2.009],
                "c": [2.25, 2.26, 2.249],
            },
        },
    )
    write(
        run / "board" / "soak.json",
        {
            "runs": [
                {"target": t, "windows_per_s": r}
                for t, r in (("fpga", 2380.0), ("c", 450.0), ("idle", 0.0))
            ]
        },
    )
    write(
        run / "bench_host.json",
        {
            **PROV,
            "machine": {"label": "development PC, not the board", "cpu": "Apple M4"},
            "runs": [{"n_channels": 4, "cpu_us": {"median": 213.3}, "wall_us": {"median": 215.0}}],
        },
    )
    write(
        run / "external" / "siena" / "results.json",
        {
            **PROV,
            "dataset": {"sha256sums_sha256": "34" * 32},
            "protocol": {
                "min_scorable_leading_seizures": 1,
                "min_interictal_h": 3.0,
                "notch_hz": 50.0,
            },
            "patients": [
                {
                    "patient": p,
                    "recorded_h": 9.75,
                    "n_seizures": 3,
                    "n_leading": 2,
                    "n_scorable": 2,
                    "interictal_h": 6.5,
                    "included": True,
                    "reasons": [],
                }
                for p in ("PN01", "PN03")
            ]
            + [
                {
                    "patient": "PN05",
                    "recorded_h": 6.0,
                    "n_seizures": 3,
                    "n_leading": 3,
                    "n_scorable": 3,
                    "interictal_h": 0.0,
                    "included": False,
                    "reasons": ["0.00 interictal hours, fewer than 3"],
                }
            ],
            "dropped": [
                {"patient": "PN00", "reason": "seizure 3 ends at 19.29.29, outside PN00-3.edf"}
            ],
            "included": ["PN01", "PN03"],
            "not_evaluated": [],
            "results": {
                "PN01": {
                    "results": {
                        s: patient_result("PN01", s, rng) for s in ("base", "calibA", "ftB1")
                    }
                },
                "PN03": {
                    "results": {s: patient_result("PN03", s, rng) for s in ("base", "calibA")}
                },
            },
            "summary": {
                "base": summary("base", rng, n_patients=2),
                "calibA": summary("calibA", rng, n_patients=2),
                "ftB1": summary("ftB1", rng, n_patients=2),
            },
        },
    )
    write(
        project / "baseline" / "results.json", {**PROV, "summary": {"loso": summary("loso", rng)}}
    )
    for step in ("host", "csim", "cosim"):
        write(
            project / "hw" / f"{step}.json",
            {
                **PROV,
                "sets": [{"set": "sample"}, {"set": "chb07"}],
                "windows": 104,
                "checks": 91234,
                "mismatches": 0,
                "passed": True,
            },
        )
    write(
        project / "hw" / "impl.json",
        {
            **PROV,
            "utilization": {
                "Slice LUTs": {"used": 12034, "available": 53200, "pct": 22.62},
                "DSPs": {"used": 41, "available": 220, "pct": 18.64},
            },
            "clock_mhz": 100.0,
            "fclk0_actual_mhz": 100.0,
            "fmax_estimate_mhz": 131.4,
            "power": {"pl_dynamic_w": 0.142, "values": {"Dynamic (W)": 1.6}},
        },
    )
    return cfg, project_cfg


def report_of(
    tmp: Path, cfg: Config, project_cfg: Config, **kw: Any
) -> tuple[str, dict[str, Any], dict[str, Path]]:
    out = tmp / "reports" / "final_report.md"
    run_final_report(cfg, project_cfg, out, **kw)
    trace = json.loads(trace_path(out).read_text(encoding="utf-8"))
    roots = {"run": Path(cfg.paths.results), "project": Path(project_cfg.paths.results)}
    return out.read_text(encoding="utf-8"), trace, roots


@pytest.fixture
def full(tmp_path: Path) -> tuple[str, dict[str, Any], dict[str, Path], Path]:
    cfg, project_cfg = build(tmp_path)
    return (*report_of(tmp_path, cfg, project_cfg), tmp_path)


def test_every_number_comes_from_a_results_file(full) -> None:  # noqa: ANN001
    text, trace, roots, _ = full
    assert untraced(text, trace, roots) == []
    assert len(trace["numbers"]) > 300
    ops = Counter(r["source"]["op"] for r in trace["numbers"])
    assert set(ops) == {"value", "len", "sum", "count", "ratio", "text"}, ops


def test_a_typed_or_stale_number_is_caught(full) -> None:  # noqa: ANN001
    text, trace, roots, _ = full
    assert untraced(text + "\nAccuracy was 97.3%.\n", trace, roots) == ["97.3 has no source"]
    first = next(r for r in trace["numbers"] if r["source"]["op"] == "value" and r["fmt"] == "f2")
    path = roots[first["source"]["file"].split(":")[0]] / first["source"]["file"].split(":", 1)[1]
    data = json.loads(path.read_text())
    node = data
    for key in first["source"]["path"][:-1]:
        node = node[int(key)] if isinstance(node, list) else node[key]
    node[first["source"]["path"][-1]] = 123.456
    path.write_text(json.dumps(data))
    assert any("no longer comes from" in p for p in untraced(text, trace, roots))


def test_the_sections_labels_and_disclaimer(full) -> None:  # noqa: ANN001
    text, _, _, tmp = full
    headings = [line[3:] for line in text.splitlines() if line.startswith("## ")]
    assert [next(s for s in SECTIONS if h.startswith(s)) for h in headings] == list(SECTIONS)
    assert NOT_A_DEVICE in text.split("## Data")[0]  # R15, in the summary too
    assert VIVADO_LABEL in text and BOARD_LABEL in text  # both energy sources, labelled
    assert "Not yet available" not in text and "not yet run" not in text
    assert (tmp / "reports" / "figures" / "final_personalization_curve.png").stat().st_size > 1000
    assert "development PC, not the board" in text
    # Siena: how many patients the external test rests on, and why the others were left out.
    assert "Siena: of 3 patients checked against the inclusion rules, 2 were included" in text
    assert "Dropped before the check: 1 (the last rows)." in text
    assert (
        "the external test rests on 2 patients; 1 of the 3 checked missed Phase 1's rules, "
        "each with fewer than 3 interictal hours." in text
    )
    # The energy figures were worked out and saved under the run's results (R12).
    energy = json.loads((tmp / "run" / "energy.json").read_text())
    assert energy["board_measurement"]["targets"]["fpga"]["energy_per_inference_uj"] > 0
    assert (tmp / "run" / "data" / "cases.json").read_bytes() == (
        tmp / "processed" / "cases.json"
    ).read_bytes()


def test_unchanged_inputs_leave_the_saved_files_alone(full) -> None:  # noqa: ANN001
    _, _, roots, tmp = full
    energy = roots["run"] / "energy.json"
    before = energy.read_text()
    cfg, project_cfg = build(tmp)
    report_of(tmp, cfg, project_cfg)
    assert energy.read_text() == before  # same figures: not rewritten with a new timestamp


def test_missing_results_say_what_is_missing(tmp_path: Path) -> None:
    cfg, project_cfg = build(tmp_path, full=False)
    text, trace, roots = report_of(tmp_path, cfg, project_cfg)
    assert untraced(text, trace, roots) == []
    assert text.count("Not yet available") >= 5
    for step in (
        "make hls-host",
        "make hls-csim",
        "make hls-cosim",
        "make board-compare",
        "make external-test",
    ):
        assert step in text, step


def test_the_wrong_run_is_refused(tmp_path: Path) -> None:
    cfg, project_cfg = build(tmp_path, full=False, chosen="v1, 8 channels")
    with pytest.raises(ReportError, match="Phase 4 chose v1, 8 channels"):
        run_final_report(cfg, project_cfg, tmp_path / "r.md")


def test_read_only_mode_writes_nothing_under_results(tmp_path: Path) -> None:
    cfg, project_cfg = build(tmp_path)
    report_of(tmp_path, cfg, project_cfg, refresh=False)
    assert not (tmp_path / "run" / "energy.json").exists()
    assert not (tmp_path / "run" / "data").exists()


# ------------------------------------------------------------------ the committed report


def test_the_committed_report_is_traced(repo_root: Path) -> None:
    """``reports/final_report.md`` against the committed results (the Phase 10 gate)."""
    report = repo_root / "reports" / "final_report.md"
    trace = json.loads(trace_path(report).read_text(encoding="utf-8"))
    roots = {name: repo_root / path for name, path in trace["roots"].items()}
    text = report.read_text(encoding="utf-8")
    assert untraced(text, trace, roots) == []
    assert re.search(r"^## Summary$", text, re.M) and NOT_A_DEVICE in text


def test_the_pure_phase_reports_are_regenerated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Phases 2, 5 and 6 render from results files alone, so ``make report`` rewrites
    them; a missing input leaves that report alone and says why (decisions D94)."""
    import seizure.eval.report as baseline_mod
    import seizure.personalize.report as personal_mod
    import seizure.train.quant_report as quant_mod
    from seizure.final_report import regenerate_phase_reports
    from seizure.train.train_qat import QuantError

    cfg, project_cfg = build(tmp_path)
    seen = []
    monkeypatch.setattr(
        baseline_mod, "render_baseline_report", lambda r, p: seen.append(p) or "# Phase 2\n"
    )
    monkeypatch.setattr(
        quant_mod, "run_quant_report", lambda c, p: Path(p).write_text("# Phase 5\n")
    )
    monkeypatch.setattr(
        personal_mod, "run_personalize_report", lambda c, p: Path(p).write_text("# Phase 6\n")
    )
    out = tmp_path / "reports"
    out.mkdir()
    assert set(regenerate_phase_reports(cfg, project_cfg, out).values()) == {"written"}
    assert sorted(p.name for p in out.iterdir()) == [
        "phase2_baseline.md",
        "phase5_quant.md",
        "phase6_personalization.md",
    ]
    assert seen == [(tmp_path / "project" / "baseline" / "results.json").as_posix()]

    def refuse(c: Config, p: Path) -> None:
        raise QuantError("no profile for chb01 fold 0")

    monkeypatch.setattr(quant_mod, "run_quant_report", refuse)
    (tmp_path / "project" / "baseline" / "results.json").unlink()
    other = tmp_path / "other"
    other.mkdir()
    done = regenerate_phase_reports(cfg, project_cfg, other)
    assert done["phase5_quant.md"] == "not written (QuantError: no profile for chb01 fold 0)"
    assert done["phase2_baseline.md"].startswith("not written (FileNotFoundError")
    assert [p.name for p in other.iterdir()] == ["phase6_personalization.md"]
