"""A patient's test stream end to end (SPEC.md, Tasks 9.4 and 9.5): ``seizure
export-stream`` on the host, ``board/verify/replay_stream.py`` on the stand-in board, then
``seizure board-compare`` against Phase 5's results.

Phase 5's results for one fold are made here as Phase 5 makes them: a profile with the
config's filter, golden scores from the filtered cache (``CaseData.x8`` and
``infer_batch``), and the fold evaluated with ``evaluate_test`` at a threshold that raises
alarms. The case has two recording segments and the fold's test block spans both, so the
stream carries a lead-in and two filter resets.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from board.verify import replay_stream, run_vectors
from seizure.cli import EXIT_FAILED, main
from seizure.config import Config
from seizure.data.filtered import run_filter_golden
from seizure.data.splits import rows_from_ranges
from seizure.data.stream_export import ExportError, plan_stream
from seizure.eval.alarms import smooth
from seizure.eval.metrics import evaluate_test, plan_fold
from seizure.eval.report import write_results
from seizure.golden.blob import Profile, expected_shapes, pack
from seizure.golden.cnn_int import infer_batch
from seizure.train.dataset import CaseData
from seizure.train.train_qat import profile_coeffs, profile_id, profile_path, run_dir

CASE = "chb90"  # two recording segments (tests/conftest.py)


@dataclass(frozen=True)
class Phase5:
    config: Path
    cfg: Config
    index: int
    fold: str
    test_rows: np.ndarray
    golden: np.ndarray  # host golden scores of the test rows
    alarm_times: list[float]
    blob: bytes


def _profile(cfg: Config, index: int) -> Profile:
    """Random weights, scaled and shifted so that scores vary on the synthetic signal and
    its preictal rhythm scores higher."""
    rng = np.random.default_rng(90)
    weight_shapes, bias_shapes = expected_shapes(1, cfg.n_channels)
    weights = tuple(
        np.clip(np.rint(rng.normal(0.0, 40.0, s)), -127, 127).astype(np.int64)
        for s in weight_shapes
    )
    biases = tuple(rng.integers(-2000, 2001, s) for s in bias_shapes)
    pid = profile_id(CASE, index)
    return Profile(pid, cfg.n_channels, 1, 1, (7, 8, 8), 0, profile_coeffs(cfg), weights, biases)


@pytest.fixture(scope="module")
def phase5(dataset, tmp_path_factory: pytest.TempPathFactory) -> Phase5:
    """The filtered cache, and one fold's Phase 5 results for ``CASE``."""
    cfg = dataset.cfg
    run_filter_golden(cfg, jobs=1, report_path=tmp_path_factory.mktemp("filter") / "p3.md")
    data = CaseData(CASE, cfg)
    seg = data.eval_stream["seg_idx"]

    def spread(fold) -> tuple[int, int]:  # noqa: ANN001
        rows = rows_from_ranges(fold.test_stream_rows)
        return np.unique(seg[rows]).size, fold.test_block

    fold = max((f for f in data.folds if f.scheme == "loso"), key=spread)
    assert spread(fold)[0] == 2, "no test block spans both segments"
    index = fold.test_block
    onsets = [z.onset_s for z in data.timeline.seizures]
    plan = plan_fold(CASE, fold, data.eval_stream, data.blocks, onsets, cfg)
    profile = _profile(cfg, index)
    rows = np.union1d(plan.threshold_rows, plan.test_rows)  # what Phase 5 scores
    golden = np.empty(rows.size, dtype=np.int64)
    pos = 0
    for part, x in data.x8(data.eval_stream, rows, profile.input_shift, 512):
        golden[pos : pos + part.size] = infer_batch(profile, x.numpy().astype(np.int64))["score"]
        pos += part.size
    scores = np.full(data.eval_stream.size, np.nan)
    scores[rows] = golden
    test_scores = scores[plan.test_rows]
    assert np.unique(test_scores).size > 20, "the profile scores too few distinct values"
    smoothed = smooth(test_scores, plan.test_breaks, cfg.alarms.smooth_windows)
    evaluation = evaluate_test(
        scores,
        data.eval_stream,
        plan.test_rows,
        cfg,
        threshold=float(np.quantile(smoothed, 0.75)),
        case=CASE,
        fold=fold.name,
        scheme=fold.scheme,
        test_block=fold.test_block,
        test_onset_s=plan.test_onset_s,
        all_onsets=plan.all_onsets,
        threshold_source=plan.threshold_source,
        threshold_interictal_h=0.0,
        threshold_false_alarms=0,
        val_interictal_h=plan.val_interictal_h,
    ).to_dict()
    assert evaluation["alarm_times"], "the threshold raises no alarm"
    blob = pack(profile)
    ppath = profile_path(cfg, CASE, index)
    ppath.parent.mkdir(parents=True, exist_ok=True)
    ppath.write_bytes(blob)
    out = run_dir(cfg) / CASE / f"fold_{index}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "scores.npz", stream_rows=rows, golden_scores=golden.astype(np.int32))
    record = {"path": str(ppath), "sha256": hashlib.sha256(blob).hexdigest()}
    write_results(out / "metrics.json", {"profile": record, "evaluations": [evaluation]})
    test_golden = golden[np.searchsorted(rows, plan.test_rows)]
    return Phase5(
        dataset.config,
        cfg,
        index,
        fold.name,
        plan.test_rows,
        test_golden,
        [float(t) for t in evaluation["alarm_times"]],
        blob,
    )


@pytest.fixture(scope="module")
def exported(phase5: Phase5, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """``seizure export-stream --cases chb90``: the fold is found by itself."""
    out = tmp_path_factory.mktemp("streams")
    args = ["export-stream", "--config", str(phase5.config), "--cases", CASE, "--out", str(out)]
    assert main(args) == 0
    return out


def _stem(phase5: Phase5) -> str:
    return f"{CASE}_fold{phase5.index}"


def test_export_holds_every_window_from_each_segment_start(phase5: Phase5, exported: Path) -> None:
    cfg = phase5.cfg
    data = CaseData(CASE, cfg)
    meta = json.loads((exported / f"{_stem(phase5)}.json").read_text())
    samples = np.load(exported / f"{_stem(phase5)}.npy")
    rows = rows_from_ranges(tuple(tuple(r) for r in meta["rows"]))
    assert samples.dtype == np.int16 and samples.shape == (rows.size, cfg.n_channels, 512)
    assert meta["windows"] == rows.size and meta["fold"] == phase5.fold
    stream = data.eval_stream[rows]
    assert meta["reset"] == [int(i) for i in np.flatnonzero(stream["start_sample"] == 0)]
    assert len(meta["reset"]) == 2 and meta["reset"][0] == 0  # one per segment
    raw_dir = Path(cfg.paths.interim) / CASE / "raw"
    for s in np.unique(stream["seg_idx"]):
        raw = np.load(data.timeline.cache_path(raw_dir, int(s)))
        k = np.flatnonzero(stream["seg_idx"] == s)
        assert np.array_equal(stream["start_sample"][k], np.arange(k.size) * 512)
        expected = raw[:, : k.size * 512].reshape(cfg.n_channels, k.size, 512).transpose(1, 0, 2)
        assert np.array_equal(samples[k], expected)
    scored = np.zeros(rows.size, dtype=bool)
    for a, b in meta["scored"]:
        scored[a:b] = True
    assert np.array_equal(rows[scored], phase5.test_rows)
    assert not scored[0], "the stream starts before the test block (a lead-in)"
    assert meta["t_end"] == [float(t) for t in data.eval_stream["t_end"][phase5.test_rows]]
    assert (exported / f"{_stem(phase5)}.bin").read_bytes() == phase5.blob
    assert meta["profile"]["profile_id"] == profile_id(CASE, phase5.index)
    assert meta["alarms"]["smooth_windows"] == cfg.alarms.smooth_windows
    assert meta["alarms"]["refractory_s"] == cfg.refractory_s


def test_the_board_replays_the_stream_exactly(
    phase5: Phase5,
    exported: Path,
    board,
    overlay: Path,
    tmp_path: Path,
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(replay_stream, "GOLDEN_BACKEND", None)  # numba on the host, for speed
    results = tmp_path / "results"
    common = ["--overlay", str(overlay), "--out", str(results)]
    assert run_vectors.main([str(repo_root / "vectors" / "sample"), *common]) == 0
    npy = exported / f"{_stem(phase5)}.npy"
    assert replay_stream.main([str(npy), *common, "--progress", "0"]) == 0
    summary = json.loads((results / f"stream_{_stem(phase5)}.json").read_text())
    assert summary["passed"] and summary["full"] and summary["mismatches"] == 0
    assert summary["alarm_times"] == phase5.alarm_times
    with np.load(results / f"stream_{_stem(phase5)}.npz") as saved:
        board_scores, scored = saved["board_scores"], saved["scored"]
        assert np.array_equal(board_scores, saved["golden_scores"])
        assert np.array_equal(board_scores[scored], phase5.golden)
        assert saved["alarm_times_board"].tolist() == phase5.alarm_times

    compare = ["board-compare", "--config", str(phase5.config), "--results", str(results)]
    compare += ["--streams", str(exported)]
    assert main(compare) == 0
    record = json.loads((results / "board_compare.json").read_text())
    assert record["passed"]
    assert record["patients_with_exact_stream"] == [CASE]
    assert record["patients_missing"] == ["chb91", "chb92"]
    assert [v["set"] for v in record["vector_sets"]] == ["sample"]
    (stream,) = record["streams"]
    assert all(c["ok"] for c in stream["checks"]) and len(stream["checks"]) == 7
    assert stream["alarm_times"] == phase5.alarm_times
    capsys.readouterr()

    # One board score off by one: the board no longer equals the ARM or the host.
    path = results / f"stream_{_stem(phase5)}.npz"
    with np.load(path) as saved:
        arrays = dict(saved)
    k = int(np.flatnonzero(arrays["scored"])[5])
    arrays["board_scores"][k] += 1
    np.savez_compressed(path, **arrays)
    assert main(compare) == EXIT_FAILED
    record = json.loads((results / "board_compare.json").read_text())
    failed = {c["check"] for c in record["streams"][0]["checks"] if not c["ok"]}
    assert {"board = ARM golden", "board = host golden"} <= failed
    assert not record["passed"] and record["patients_with_exact_stream"] == []
    assert "FAIL" in capsys.readouterr().out


def test_a_partial_replay_does_not_pass(
    phase5: Phase5,
    exported: Path,
    board,
    overlay: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(replay_stream, "GOLDEN_BACKEND", None)
    results = tmp_path / "results"
    npy = exported / f"{_stem(phase5)}.npy"
    args = [str(npy), "--overlay", str(overlay), "--out", str(results), "--limit", "40"]
    assert replay_stream.main([*args, "--progress", "0"]) == 1
    summary = json.loads((results / f"stream_{_stem(phase5)}.json").read_text())
    assert summary["windows"] == 40 and summary["mismatches"] == 0
    assert not summary["full"] and not summary["passed"] and summary["alarm_times"] is None
    compare = ["board-compare", "--config", str(phase5.config), "--results", str(results)]
    assert main([*compare, "--streams", str(exported)]) == EXIT_FAILED
    record = json.loads((results / "board_compare.json").read_text())
    failed = {c["check"] for c in record["streams"][0]["checks"] if not c["ok"]}
    assert "full stream" in failed and not record["vector_sets"]


def test_a_board_that_stops_answering_is_recorded(
    phase5: Phase5,
    exported: Path,
    board,
    overlay: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = board._start

    def hang_later() -> None:
        if len(board.calls) >= 30:
            board.hang = True
        original()

    monkeypatch.setattr(board, "_start", hang_later)
    results = tmp_path / "results"
    npy = exported / f"{_stem(phase5)}.npy"
    args = [str(npy), "--overlay", str(overlay), "--out", str(results), "--progress", "0"]
    assert replay_stream.main(args) == 1
    summary = json.loads((results / f"stream_{_stem(phase5)}.json").read_text())
    assert not summary["passed"] and "not done within 50 ms" in summary["aborted"]
    assert not (results / f"stream_{_stem(phase5)}.npz").exists()
    compare = ["board-compare", "--config", str(phase5.config), "--results", str(results)]
    assert main([*compare, "--streams", str(exported)]) == EXIT_FAILED
    record = json.loads((results / "board_compare.json").read_text())
    (check,) = record["streams"][0]["checks"]
    assert check["check"] == "replay" and not check["ok"]


def test_a_stream_whose_files_disagree_is_refused(
    phase5: Phase5, exported: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    copy = tmp_path / "streams"
    shutil.copytree(exported, copy)
    blob = copy / f"{_stem(phase5)}.bin"
    data = bytearray(blob.read_bytes())
    data[40] ^= 0x01
    blob.write_bytes(bytes(data))
    assert replay_stream.main([str(copy / f"{_stem(phase5)}.npy")]) == 2
    assert "SHA-256 differs" in capsys.readouterr().err


def test_export_refuses_overlapping_evaluation_windows(
    phase5: Phase5, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["export-stream", "--config", str(phase5.config), "--cases", CASE]
    assert main([*args, "--set", "data.eval_hop_s=1.0"]) == EXIT_FAILED
    assert "eval_hop_s must equal data.window_s" in capsys.readouterr().err


def _stream(starts: list[int], segs: list[int]) -> np.ndarray:
    table = np.zeros(
        len(starts),
        dtype=[
            ("seg_idx", np.int64),
            ("start_sample", np.int64),
            ("segment_break", bool),
            ("t_end", float),
        ],
    )
    table["seg_idx"], table["start_sample"] = segs, starts
    table["segment_break"] = table["start_sample"] == 0
    table["t_end"] = np.arange(len(starts)) * 2.0 + 2.0
    return table


def test_plan_stream_takes_each_segment_from_its_start() -> None:
    stream = _stream([0, 512, 1024, 1536, 0, 512, 1024], [0, 0, 0, 0, 1, 1, 1])
    fold = SimpleNamespace(name="f", test_stream_rows=((2, 4), (4, 6)))
    plan = plan_stream(stream, fold, 512)
    assert plan.rows.tolist() == [0, 1, 2, 3, 4, 5]
    assert plan.reset.tolist() == [True, False, False, False, True, False]
    assert plan.scored.tolist() == [False, False, True, True, True, True]
    assert plan.breaks.tolist() == [0, 2]  # the block's first window, and segment 1's start
    assert plan.t_end.tolist() == [6.0, 8.0, 10.0, 12.0]


@pytest.mark.parametrize(
    ("starts", "rows", "message"),
    [
        ([0, 256, 512, 768], ((2, 3),), "do not tile"),  # overlapping windows
        ([0, 512, 1024, 1536], (), "no test windows"),
    ],
)
def test_plan_stream_refuses(starts: list[int], rows: tuple, message: str) -> None:
    fold = SimpleNamespace(name="f", test_stream_rows=rows)
    with pytest.raises(ExportError, match=message):
        plan_stream(_stream(starts, [0] * len(starts)), fold, 512)
