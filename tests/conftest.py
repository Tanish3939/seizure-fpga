"""Shared fixtures (including a small synthetic dataset on disk), plus the no-skip guard.

Definition of done 1 and R13: ``make test`` must pass with no skipped or xfailed
tests, except tests marked ``board`` or ``vivado``. ``make test`` deselects those
markers. Any other skip, xfail or xpass fails the run here, even when every test
passed.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import yaml

from seizure.config import Config, load_config
from seizure.data.labels import LabelParams, seizure_labels
from seizure.data.splits import make_blocks, make_folds, save_folds
from seizure.data.timeline import Segment, Seizure, Timeline
from seizure.data.windows import WindowParams, build_windows, save_windows

REPO_ROOT = Path(__file__).resolve().parents[1]
EXEMPT_MARKERS = frozenset({"board", "vivado"})

_not_allowed: set[str] = set()


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def default_config_path() -> Path:
    return REPO_ROOT / "configs" / "default.yaml"


@pytest.fixture(scope="session")
def c_baseline(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The C baseline (``cpu_baseline/cnn_int.c``, Task 10.1), built once with its
    Makefile and the system C compiler."""
    build = tmp_path_factory.mktemp("cpu_baseline")
    done = subprocess.run(
        ["make", "-s", "-C", str(REPO_ROOT / "cpu_baseline"), f"BUILD={build}", "all"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return build / "cnn_int"


@pytest.fixture
def rng(default_config_path: Path) -> np.random.Generator:
    """Random generator seeded from the config seed (R12)."""
    return np.random.default_rng(load_config(default_config_path).seed)


# ------------------------------------------------- a synthetic dataset, as `make data` leaves it

#: Short horizons so that a case fits in under two hours of signal (as in tests/data).
LABELS = {
    "sph_min": 1,
    "sop_min": 2,
    "leading_gap_min": 3,
    "interictal_margin_h": 0.0625,
    "min_interictal_h": 0.1,
    "max_seizures_per_day": 1000,
}
SEIZURE_S = 30.0
RHYTHM_HZ = 20.0  # a beta rhythm that the preictal windows carry


@dataclass(frozen=True)
class CasePlan:
    segments: tuple[tuple[float, float], ...]  # (start_s, end_s) of each file
    onsets: tuple[float, ...]


#: chb90 and chb91 have interictal time in every block. chb92 has none before its last
#: block, like chb23 (O13), so its last LOSO fold and its chronological fold cannot train.
PLANS = {
    "chb90": CasePlan(((0.0, 3000.0), (3060.0, 6000.0)), (700.0, 1900.0, 3700.0, 4900.0)),
    "chb91": CasePlan(((0.0, 5400.0),), (800.0, 2000.0, 3200.0, 4400.0)),
    "chb92": CasePlan(((0.0, 3000.0),), (200.0, 600.0, 1000.0, 1400.0)),
}


@dataclass(frozen=True)
class Dataset:
    config: Path
    cfg: Config
    cases: tuple[str, ...]


def _write_case(case: str, plan: CasePlan, cfg: Config, rng: np.random.Generator) -> None:
    fs = float(cfg.data.fs)
    channels = tuple(cfg.data.channels)
    segments = tuple(
        Segment(f"{case}_{i + 1:02d}.edf", a, round((b - a) * fs), True, "2000-01-01T00:00:00")
        for i, (a, b) in enumerate(plan.segments)
    )
    seizures = tuple(Seizure(segments[0].file, t, t + SEIZURE_S) for t in plan.onsets)
    timeline = Timeline(case, fs, channels, "2000-01-01T00:00:00", 0.25, segments, seizures, ())
    params = LabelParams.from_config(cfg)
    flags = seizure_labels(timeline, params)
    assert flags.scorable_ids == list(range(len(plan.onsets)))
    interim = Path(cfg.paths.interim) / case
    raw_dir = interim / "raw"
    raw_dir.mkdir(parents=True)
    for i, seg in enumerate(segments):
        t = seg.start_s + np.arange(seg.n_samples) / fs
        signal = rng.normal(scale=60.0, size=(len(channels), seg.n_samples))
        for onset in plan.onsets:
            lo, hi = onset - params.sph_s - params.sop_s, onset - params.sph_s
            inside = (t >= lo) & (t < hi)
            signal[:, inside] += 400.0 * np.sin(2 * np.pi * RHYTHM_HZ * t[inside])
        np.save(timeline.cache_path(raw_dir, i), np.round(signal).astype(np.int16))
    timeline.save(interim / "timeline.json")
    blocks = make_blocks(timeline.seizures, flags.scorable_ids, timeline.end_s, params)
    train, stream = build_windows(timeline, flags, params, WindowParams.from_config(cfg), blocks)
    folds = make_folds(
        train,
        stream,
        blocks,
        buffer_s=cfg.splits.boundary_buffer_min * 60.0,
        val_fraction=cfg.splits.val_tail_fraction,
        window_samples=cfg.data.window_samples,
    )
    processed = Path(cfg.paths.processed) / case
    save_windows(processed / "windows.npz", train, stream)
    save_folds(processed / "folds.json", case, blocks, folds, {"synthetic": True})


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Dataset:
    """Three included cases on disk and an experiment config pointing at them."""
    work = tmp_path_factory.mktemp("baseline")
    config = work / "experiment.yaml"
    experiment = {
        "extends": str(REPO_ROOT / "configs" / "default.yaml"),
        "paths": {
            "interim": str(work / "interim"),
            "processed": str(work / "processed"),
            "results": str(work / "results"),
        },
        "labels": LABELS,
        "splits": {"boundary_buffer_min": 1},
    }
    config.write_text(yaml.safe_dump(experiment), encoding="utf-8")
    cfg = load_config(config)
    rng = np.random.default_rng(cfg.seed)
    for case, plan in PLANS.items():
        _write_case(case, plan, cfg, rng)
    cases = {"included": sorted(PLANS), "cases": [{"case": c} for c in sorted(PLANS)]}
    (Path(cfg.paths.processed) / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    return Dataset(config, cfg, tuple(sorted(PLANS)))


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if EXEMPT_MARKERS & set(report.keywords):
        return
    if report.skipped or hasattr(report, "wasxfail"):
        _not_allowed.add(report.nodeid)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if hasattr(session.config, "workerinput"):
        return  # an xdist worker; the controller sees every report
    if _not_allowed and exitstatus == pytest.ExitCode.OK:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter) -> None:
    if _not_allowed:
        terminalreporter.section("skipped or xfailed tests are not allowed (R13)", red=True)
        for nodeid in sorted(_not_allowed):
            terminalreporter.write_line(f"  {nodeid}")
        terminalreporter.write_line(
            "Only tests marked board or vivado may be skipped. Fix or remove the tests above."
        )
