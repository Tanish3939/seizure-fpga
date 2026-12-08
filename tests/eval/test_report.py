"""Tests for seizure.eval.report: results files and the Phase 2 report text."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from seizure.eval.report import json_safe, render_baseline_report, write_results


def test_json_safe_makes_plain_finite_values() -> None:
    value = {
        "a": np.float64(1.5),
        "b": [np.int32(3), math.nan, (math.inf, -math.inf)],
        "c": {1: np.bool_(True)},
        "d": None,
    }
    assert json_safe(value) == {"a": 1.5, "b": [3, None, [None, None]], "c": {"1": True}, "d": None}


def test_results_are_strict_json(tmp_path: Path) -> None:
    path = tmp_path / "deep" / "results.json"
    write_results(path, {"fpr_per_h": math.nan, "x": np.float32(0.25)})
    assert json.loads(path.read_text(encoding="utf-8")) == {"fpr_per_h": None, "x": 0.25}
    assert not (tmp_path / "deep" / "results.json.tmp").exists()


def _results(passed: bool = True) -> dict:
    fold = {
        "case": "chb90",
        "fold": "loso_00",
        "scheme": "loso",
        "test_block": 0,
        "threshold": 1.23456,
        "threshold_source": "training",
        "threshold_interictal_h": 2.0,
        "threshold_false_alarms": 0,
        "val_interictal_h": 0.5,
        "n_seizures": 1,
        "n_predicted": 1,
        "false_alarms": 2,
        "interictal_h": 10.0,
        "fpr_per_h": 0.2,
        "test_h": 12.0,
        "tiw": 0.0625,
        "alarm_times": [1.0, 2.0, 3.0],
    }
    patient = {
        "case": "chb90",
        "scheme": "loso",
        "n_folds": 1,
        "n_seizures": 1,
        "n_predicted": 1,
        "sensitivity": 1.0,
        "false_alarms": 2,
        "interictal_h": 10.0,
        "fpr_per_h": 0.2,
        "test_h": 12.0,
        "tiw": 0.0625,
        "chance_sensitivity": 0.07,
        "ioc": 0.93,
        "p_value": 0.07,
        "significant": False,
        "window_auc": None,
        "surrogate_p": None,
    }
    summary = {
        "scheme": "loso",
        "n_patients": 1,
        "n_significant": 0,
        "alpha": 0.05,
        "median_sensitivity": 1.0,
        "median_fpr_per_h": 0.2,
        "median_tiw": 0.0625,
        "median_window_auc": None,
        "n_without_interictal": 0,
    }
    check = {
        "trials": 200,
        "significant": 7,
        "fraction": 0.035,
        "ci95": [0.014, 0.071],
        "p_above_alpha": 0.86,
        "passed": passed,
    }
    return {
        "config_sha256": "ab" * 32,
        "git_commit": "0123456789ab",
        "seed": 1234,
        "generated_utc": "2026-12-07T00:00:00+00:00",
        "protocol": {
            "eval_hop_s": 2.0,
            "settle_s": 30.0,
            "smooth_windows": 30,
            "threshold_mode": "target_fpr",
            "target_fpr_per_h": 0.15,
            "percentile_step": 0.5,
            "min_val_interictal_h": 1.0,
            "val_tail_fraction": 0.25,
            "boundary_buffer_min": 10,
            "refractory_s": 1800.0,
            "sph_min": 5,
            "sop_min": 25,
            "chance_test": "snyder",
            "alpha": 0.05,
            "surrogates": 0,
            "calibration_repeats": 200,
            "features": {"bands_hz": [[0.5, 4.0], [4.0, 8.0]], "welch_nperseg": 256},
            "model": {"class_weight": "balanced"},
        },
        "cases": ["chb90"],
        "summary": {"loso": summary},
        "patients": {"loso": [patient], "chronological": []},
        "calibration": {"repeats": 200, "alpha": 0.05, "loso": check, "passed": passed},
        "skipped": [{"case": "chb90", "fold": "chronological", "scheme": "x", "reason": "why"}],
        "folds": [fold],
    }


def test_the_report_states_the_protocol_and_the_numbers() -> None:
    text = render_baseline_report(_results(), "results/baseline/results.json")
    assert text.startswith("# Phase 2: evaluation harness and band-power baseline\n")
    assert "Research demonstrator, not a medical device." in text
    assert "`results/baseline/results.json`" in text and "`abababababab`" in text
    for phrase in (
        "averaged over the last 30 windows (60 s)",
        "first 30 s of a recording file",
        "at least 30 min have passed",
        "at most 0.15",
        "under 1 interictal hour",
        "(1 fold, listed below)",
        "[t + 5 min, t + 30 min]",
        "p < 0.05",
        "0.5–4, 4–8 Hz",
    ):
        assert phrase in text, phrase
    assert (
        "| chb90 | 1 | 1 | 1 | 1.00 | 2 | 10.0 | 0.20 | 6.2% | 0.070 | +0.930 | 0.07 | no | – |"
        in text
    )
    assert "| loso | 1 | 0 | 1.00 | 0.20 | 6.2% | – |" in text
    assert "| loso | 200 | 7 | 3.50% | 1.40%–7.10% | 0.86 | passed |" in text
    assert "| chb90 | chronological | why |" in text
    assert "| chb90 | loso_00 | 0.50 | 2.0 |" in text
    assert (
        "| chb90 | loso_00 | 1.235 | training | 2.0 | 0 | 3 | 1/1 | 2 | 10.0 | 12.0 | 6.2% |"
        in text
    )
    assert "No patient has a fold of this kind." in text
    assert "**Passed**" in text


def test_a_failed_check_is_loud() -> None:
    text = render_baseline_report(_results(passed=False), "r.json")
    assert "| FAILED |" in text and "**FAILED**" in text


@pytest.mark.parametrize("missing", ["summary", "calibration"])
def test_the_report_needs_complete_results(missing: str) -> None:
    results = _results()
    del results[missing]
    with pytest.raises(KeyError):
        render_baseline_report(results, "r.json")
