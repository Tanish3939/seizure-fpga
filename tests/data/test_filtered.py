"""Tests for seizure.data.filtered: the filtered cache and the input shift (Tasks 3.4, 3.5),
and ``seizure filter-golden`` end to end on the synthetic dataset."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from seizure.cli import main
from seizure.config import config_hash, load_config
from seizure.data import filtered
from seizure.data.filtered import (
    FilterError,
    abs_histogram,
    choose_input_shift,
    coverage,
    filter_segment,
    hist_percentile,
    run_filter_golden,
    saturated_count,
    signed_histogram,
)
from seizure.data.splits import load_folds, rows_from_ranges
from seizure.data.timeline import Timeline
from seizure.data.windows import load_windows
from seizure.golden.filter_coeffs import coeffs_path, design_sos, load_coeffs, quantize_sos
from seizure.golden.filter_fixed import N3_FORMAT, filter_fast, to_x8, to_y16

N3_60HZ = [
    [16375227, -3210106, 16375227, -3210106, 15973237],
    [2301161, 4602323, 2301161, -11984400, 4495857],
    [16777216, -33554432, 16777216, -33263368, 16488715],
]


@pytest.fixture(scope="module")
def coeffs(default_config_path: Path) -> np.ndarray:
    return quantize_sos(design_sos(load_config(default_config_path)))


def _rshift_round(v: int, s: int) -> int:
    """N4's rounding shift, written out: add 2^(s-1), then shift right."""
    return v if s == 0 else (v + (1 << (s - 1))) >> s


# ------------------------------------------------------------------------- histograms


def _samples(rng: np.random.Generator) -> list[np.ndarray]:
    edges = np.array([-32768, -32767, -1, 0, 1, 32766, 32767], dtype=np.int16)
    return [
        rng.integers(-32768, 32768, size=5000).astype(np.int16),
        np.round(rng.normal(scale=900.0, size=20_000)).clip(-32768, 32767).astype(np.int16),
        np.concatenate([edges, rng.integers(-300, 300, size=3000).astype(np.int16)]),
        np.full(17, -32768, dtype=np.int16),
        np.zeros(1, dtype=np.int16),
        np.array([5, -5, 5, -6], dtype=np.int16),
    ]


@pytest.mark.parametrize("q", [0, 1, 25, 50, 99, 99.9, 99.99, 100])
def test_hist_percentile_matches_numpy(rng: np.random.Generator, q: float) -> None:
    for y in _samples(rng):
        expected = np.percentile(np.abs(y.astype(np.int64)), q)
        got = hist_percentile(abs_histogram(signed_histogram(y)), q)
        assert float(got) == pytest.approx(expected, rel=1e-12, abs=1e-9)


def test_abs_histogram_folds_both_signs() -> None:
    y = np.array([-32768, -2, -1, 0, 1, 1, 32767], dtype=np.int16)
    h = abs_histogram(signed_histogram(y))
    assert h.shape == (32769,)
    assert h.sum() == y.size
    assert {int(i): int(h[i]) for i in np.flatnonzero(h)} == {0: 1, 1: 3, 2: 1, 32767: 1, 32768: 1}


def test_histogram_inputs_are_checked() -> None:
    with pytest.raises(TypeError, match="int16"):
        signed_histogram(np.zeros(3, dtype=np.int32))
    with pytest.raises(ValueError, match="histogram"):
        abs_histogram(np.zeros(10, dtype=np.int64))
    with pytest.raises(ValueError, match="no samples"):
        hist_percentile(np.zeros(32769, dtype=np.int64), 50)
    with pytest.raises(ValueError, match="percentile"):
        hist_percentile(abs_histogram(signed_histogram(np.zeros(4, np.int16))), 101)


def _shift_reference(abs_values: np.ndarray, q: float) -> int:
    """Task 3.5 as written: the smallest s in [0, 15] with p(|y16|) / 2^s <= 127."""
    p = np.percentile(abs_values, q)
    return next(s for s in range(16) if p / 2**s <= 127)


@pytest.mark.parametrize(
    ("value", "shift"),
    [(0, 0), (127, 0), (128, 1), (254, 1), (255, 2), (508, 2), (509, 3), (32767, 9), (32768, 9)],
)
def test_choose_input_shift_at_the_boundaries(value: int, shift: int) -> None:
    y = np.full(1000, value, dtype=np.int64).clip(-32768, 32767).astype(np.int16)
    if value == 32768:
        y[:] = -32768
    assert choose_input_shift(abs_histogram(signed_histogram(y))) == shift


def test_choose_input_shift_matches_the_rule(rng: np.random.Generator) -> None:
    for y in _samples(rng):
        expected = _shift_reference(np.abs(y.astype(np.int64)), 99.9)
        assert choose_input_shift(abs_histogram(signed_histogram(y))) == expected


def test_choose_input_shift_uses_the_999th_percentile() -> None:
    # 1,000 samples: 998 small, two large. p99.9 interpolates between the 999th and
    # 1000th order statistics, so the two outliers decide nothing on their own.
    y = np.zeros(1000, dtype=np.int16)
    y[-2:] = 20000
    p = hist_percentile(abs_histogram(signed_histogram(y)), filtered.INPUT_SHIFT_PERCENTILE)
    assert float(p) == pytest.approx(np.percentile(y.astype(float), 99.9))
    assert choose_input_shift(abs_histogram(signed_histogram(y))) == _shift_reference(y, 99.9)


@pytest.mark.parametrize("shift", range(16))
def test_saturated_count_matches_n4(rng: np.random.Generator, shift: int) -> None:
    y = np.concatenate(
        [
            rng.integers(-32768, 32768, size=4000).astype(np.int16),
            np.array([-32768, 32767, 127, 128, -128, -129, 254, 255, -257, -258], np.int16),
        ]
    )
    expected = sum(not -128 <= _rshift_round(int(v), shift) <= 127 for v in y)
    assert saturated_count(signed_histogram(y), shift) == expected
    # The same count from the golden model's x8 path: saturated values sit at the rails.
    x8 = to_x8(y, shift).astype(np.int64)
    pre = np.array([_rshift_round(int(v), shift) for v in y])
    assert int(((x8 == 127) & (pre > 127)).sum() + ((x8 == -128) & (pre < -128)).sum()) == expected


def test_coverage_marks_window_samples() -> None:
    mask = coverage(np.array([0, 10, 12]), 4, 20)
    assert np.flatnonzero(mask).tolist() == [0, 1, 2, 3, 10, 11, 12, 13, 14, 15]
    assert coverage(np.array([16]), 4, 20).sum() == 4  # a window may end at the last sample
    assert not coverage(np.zeros(0, dtype=np.int64), 4, 20).any()
    with pytest.raises(ValueError, match="past the segment"):
        coverage(np.array([17]), 4, 20)


# -------------------------------------------------------------------------- filtering


def test_filter_segment_equals_one_call(
    coeffs: np.ndarray, rng: np.random.Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Task 3.4 relies on Task 3.3's chunk rule: chunks with the state carried over give
    the same y16 as one call over the whole segment."""
    raw = rng.integers(-32768, 32768, size=(4, 5555)).astype(np.int16)
    y, _ = filter_fast(raw, coeffs)
    expected = to_y16(y, N3_FORMAT.state_frac)
    monkeypatch.setattr(filtered, "CHUNK_SAMPLES", 512)
    got = filter_segment(raw, coeffs, N3_FORMAT)
    assert got.dtype == np.int16
    np.testing.assert_array_equal(got, expected)


def test_filter_segment_checks_its_input(coeffs: np.ndarray) -> None:
    with pytest.raises(ValueError, match="int16"):
        filter_segment(np.zeros((4, 10), dtype=np.int32), coeffs, N3_FORMAT)
    with pytest.raises(ValueError, match="int16"):
        filter_segment(np.zeros(10, dtype=np.int16), coeffs, N3_FORMAT)


# ----------------------------------------------------------------- end to end (synthetic)


@pytest.fixture(scope="module")
def outcome(dataset, tmp_path_factory: pytest.TempPathFactory):
    report = tmp_path_factory.mktemp("report") / "phase3_filter.md"
    results = run_filter_golden(dataset.cfg, jobs=2, report_path=report)
    return results, report


def _direct_y16(raw: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    y, _ = filter_fast(np.asarray(raw), coeffs)
    return to_y16(y, N3_FORMAT.state_frac)


def test_coefficient_files_are_written(dataset, outcome) -> None:
    interim = Path(dataset.cfg.paths.interim)
    assert load_coeffs(coeffs_path(interim, 60)).tolist() == N3_60HZ
    fifty = load_coeffs(coeffs_path(interim, 50))
    np.testing.assert_array_equal(fifty[1:], N3_60HZ[1:])
    assert fifty[0].tolist() == [16440902, -11077546, 16440902, -11077546, 16104588]


def test_cache_holds_every_usable_file(dataset, outcome) -> None:
    coeffs = np.array(N3_60HZ)
    for case in dataset.cases:
        interim = Path(dataset.cfg.paths.interim) / case
        timeline = Timeline.load(interim / "timeline.json")
        manifest = json.loads((interim / "filt" / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["coeffs"] == N3_60HZ
        assert manifest["config_sha256"] == config_hash(dataset.cfg)
        usable = [s for s in timeline.segments if s.usable]
        assert [f["file"] for f in manifest["files"]] == [s.file for s in usable]
        for i, seg in enumerate(timeline.segments):
            raw = np.load(timeline.cache_path(interim / "raw", i))
            cached = np.load(interim / "filt" / f"{seg.stem}.npy", mmap_mode="r")
            assert isinstance(cached, np.memmap)
            assert cached.dtype == np.int16
            assert cached.shape == raw.shape
            np.testing.assert_array_equal(cached, _direct_y16(raw, coeffs))
        leftovers = [p.name for p in (interim / "filt").iterdir() if p.name.startswith(".")]
        assert leftovers == []


def test_input_shift_is_chosen_on_training_samples_only(dataset, outcome) -> None:
    results, _ = outcome
    cfg = dataset.cfg
    width = cfg.data.window_samples
    for case in dataset.cases:
        interim = Path(cfg.paths.interim) / case
        timeline = Timeline.load(interim / "timeline.json")
        train, stream = load_windows(Path(cfg.paths.processed) / case / "windows.npz")
        _, folds, _ = load_folds(Path(cfg.paths.processed) / case / "folds.json")
        y16 = [np.load(interim / "filt" / f"{seg.stem}.npy") for seg in timeline.segments]
        stored = {f["fold"]: f for f in results["cases"][case]["folds"]}
        assert set(stored) == {f.name for f in folds}

        def covered(table: np.ndarray, y16: list[np.ndarray] = y16) -> np.ndarray:
            parts = []
            for seg_idx, y in enumerate(y16):
                starts = table["start_sample"][table["seg_idx"] == seg_idx]
                idx = np.unique((starts[:, None] + np.arange(width)).reshape(-1))
                parts.append(y[:, idx].reshape(-1))
            return np.concatenate(parts).astype(np.int64)

        for fold in folds:
            rows = rows_from_ranges(fold.train_rows)
            assert not set(rows) & set(rows_from_ranges(fold.val_rows))
            values = covered(train[rows])
            shift = _shift_reference(np.abs(values), 99.9)
            s = stored[fold.name]
            assert s["input_shift"] == shift
            assert s["train_samples"] == values.size
            assert s["train_p999"] == pytest.approx(np.percentile(np.abs(values), 99.9))
            pre = np.array([_rshift_round(int(v), shift) for v in values])
            assert s["train_saturated"] == pytest.approx(np.mean((pre < -128) | (pre > 127)))
            test = covered(stream[rows_from_ranges(fold.test_stream_rows)])
            assert s["test_samples"] == test.size
            pre = np.array([_rshift_round(int(v), shift) for v in test])
            assert s["test_saturated"] == pytest.approx(np.mean((pre < -128) | (pre > 127)))


def test_case_percentiles_skip_the_settling_time(dataset, outcome) -> None:
    results, _ = outcome
    settle = round(dataset.cfg.filter.settle_s * dataset.cfg.data.fs)
    for case in dataset.cases:
        interim = Path(dataset.cfg.paths.interim) / case
        timeline = Timeline.load(interim / "timeline.json")
        values = np.concatenate(
            [
                np.load(interim / "filt" / f"{seg.stem}.npy")[:, settle:].reshape(-1)
                for seg in timeline.segments
            ]
        ).astype(np.int64)
        c = results["cases"][case]
        assert c["settled_samples"] == values.size
        assert c["files"] == len(timeline.segments)
        assert c["max_abs"] == int(np.abs(values).max())
        for name, q in (("p50", 50), ("p99", 99), ("p99.9", 99.9), ("p99.99", 99.99)):
            assert c["abs_percentiles"][name] == pytest.approx(np.percentile(np.abs(values), q))


def test_results_and_report(dataset, outcome) -> None:
    results, report = outcome
    path = Path(dataset.cfg.paths.results) / "filter" / "results.json"
    stored = json.loads(path.read_text(encoding="utf-8"))  # strict JSON: no NaN
    assert stored["config_sha256"] == config_hash(dataset.cfg)
    assert stored["seed"] == dataset.cfg.seed
    assert stored["snr"]["passed"] is True
    assert stored["snr"]["snr_db"] >= 80.0
    assert stored["snr"]["50"] >= 80.0
    assert stored["filter"]["state_limit_bits"] == 37
    assert stored["state_bound"]["worst_log2"] < 37
    assert abs(stored["response"]["max_passband_diff_db"]) < 0.01
    text = report.read_text(encoding="utf-8")
    assert text.startswith("# Phase 3: fixed-point filter golden model")
    assert "not a medical device" in text
    for heading in ("## Filter (N3)", "## Frequency response", "## SNR against float64"):
        assert heading in text
    assert "**passed**" in text
    for case in dataset.cases:
        assert f"| {case} |" in text
    figure = report.parent / "figures" / "phase3_filter_response.png"
    assert figure.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert "](figures/phase3_filter_response.png)" in text


def test_a_fixed_input_shift_is_honoured(dataset, tmp_path: Path) -> None:
    cfg = dataset.cfg.model_copy(
        update={
            "quant": dataset.cfg.quant.model_copy(update={"input_shift": 3}),
            "paths": dataset.cfg.paths.model_copy(update={"results": str(tmp_path / "res")}),
        }
    )
    results = run_filter_golden(cfg, ["chb91"], jobs=1, report_path=tmp_path / "r.md")
    assert {f["input_shift"] for f in results["cases"]["chb91"]["folds"]} == {3}
    assert results["input_shift"]["mode"] == 3


def test_unknown_or_missing_cases_are_refused(dataset, tmp_path: Path) -> None:
    with pytest.raises(FilterError, match="not included"):
        run_filter_golden(dataset.cfg, ["chb99"], report_path=tmp_path / "r.md")
    empty = dataset.cfg.model_copy(
        update={"paths": dataset.cfg.paths.model_copy(update={"processed": str(tmp_path)})}
    )
    with pytest.raises(FilterError, match="make data"):
        run_filter_golden(empty, report_path=tmp_path / "r.md")
    assert not (tmp_path / "r.md").exists()


def test_cli_runs_the_gate(dataset, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    report = tmp_path / "phase3.md"
    code = main(
        ["filter-golden", "--config", str(dataset.config), "--report", str(report), "--jobs", "2"]
    )
    out = capsys.readouterr().out
    assert code == 0, out
    assert "3 cases filtered" in out
    assert "passed" in out
    assert report.is_file()
