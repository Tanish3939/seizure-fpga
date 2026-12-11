"""The NumPy golden model as a CPU baseline (SPEC.md, Task 10.1).

``python -m board.benchmark.cpu_numpy`` runs the windows of an input file one at a time
through ``board/_golden`` (``run_windows``: the N3 filter, then the CNN), the same model
that made the vectors, with its NumPy filter loop forced (no numba on the board). It
mirrors ``cnn_int bench`` and ``cnn_int soak`` so ``board/benchmark/bench.py`` reads both
the same way:

    python -m board.benchmark.cpu_numpy --windows N --warmup N [--cpu K] PROFILE INPUT
    python -m board.benchmark.cpu_numpy --seconds S [--cpu K] PROFILE INPUT

INPUT holds whole windows packed as H3 (``input.bin``); they are cycled, the first one
resets the filter and the state carries on from window to window. ``--cpu`` pins the
process to one core where the OS allows it (Linux). Prints one JSON object: per timed
window the thread CPU time and the wall time in ns, and the sum of every score, which
must equal the C baseline's and the accelerator's on the same windows.

Standard library and NumPy only (R11).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from board._golden.blob import unpack
from board._golden.vectors import FLAG_RESET_FILTER, run_windows

WINDOW = 512
#: Thread pools of NumPy's maths libraries: one thread, so one core does all the work.
ONE_THREAD_ENV = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def pin(cpu: int | None) -> bool:
    """Pin this process to ``cpu``; False where the OS has no affinity call (macOS)."""
    if cpu is None or not hasattr(os, "sched_setaffinity"):
        return False
    os.sched_setaffinity(0, {int(cpu)})
    return True


def read_windows(path: str | Path, n_channels: int) -> np.ndarray:
    """The windows of an H3 input file: int16 ``(n_windows, n_channels, 512)``."""
    data = Path(path).read_bytes()
    per_window = 2 * n_channels * WINDOW
    if not data or len(data) % per_window:
        raise ValueError(f"{path} does not hold whole windows of {n_channels} channels")
    x = np.frombuffer(data, dtype="<i2").reshape(-1, WINDOW, n_channels)
    return np.ascontiguousarray(x.transpose(0, 2, 1)).astype(np.int16)


def run(
    profile_path: str | Path,
    input_path: str | Path,
    *,
    windows: int | None = None,
    warmup: int = 0,
    seconds: float | None = None,
    cpu: int | None = None,
) -> dict[str, Any]:
    """Time ``windows`` windows after ``warmup``, or run for ``seconds``; see the module."""
    pinned = pin(cpu)
    profile = unpack(Path(profile_path).read_bytes())
    x = read_windows(input_path, profile.n_channels)
    reset = np.array([FLAG_RESET_FILTER], dtype=np.uint32)
    carry = np.zeros(1, dtype=np.uint32)
    state = None
    score_sum = 0
    wall: list[int] = []
    cpu_ns: list[int] = []
    begun = time.perf_counter_ns()
    deadline = None if seconds is None else begun + int(seconds * 1e9)
    k = 0
    while (deadline is None and k < warmup + (windows or 0)) or (
        deadline is not None and time.perf_counter_ns() < deadline
    ):
        window = x[k % len(x)][None]
        t0, c0 = time.perf_counter_ns(), time.thread_time_ns()
        expected, state = run_windows(
            profile, window, reset if k == 0 else carry, state=state, backend="numpy"
        )
        c1, t1 = time.thread_time_ns(), time.perf_counter_ns()
        score_sum += int(expected.score[0])
        if deadline is None and k >= warmup:
            wall.append(t1 - t0)
            cpu_ns.append(c1 - c0)
        k += 1
    elapsed = time.perf_counter_ns() - begun
    record: dict[str, Any] = {
        "program": "board/_golden (NumPy)",
        "profile_id": profile.profile_id,
        "n_channels": profile.n_channels,
        "input_windows": len(x),
        "cpu": cpu,
        "pinned": pinned,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
        "score_sum": score_sum,
    }
    if deadline is None:
        record.update({"warmup": warmup, "windows": len(wall), "wall_ns": wall, "cpu_ns": cpu_ns})
    else:
        record.update(
            {
                "mode": "soak",
                "windows": k,
                "seconds": elapsed / 1e9,
                "windows_per_s": k * 1e9 / elapsed,
            }
        )
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m board.benchmark.cpu_numpy", description=__doc__)
    ap.add_argument("profile", type=Path)
    ap.add_argument("input", type=Path)
    ap.add_argument("--windows", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--cpu", type=int, default=None)
    args = ap.parse_args(argv)
    timed = args.windows is not None and args.warmup is not None
    if timed == (args.seconds is not None) or (timed and (args.windows < 1 or args.warmup < 0)):
        ap.error("give --windows N and --warmup N, or --seconds S")
    record = run(
        args.profile,
        args.input,
        windows=args.windows,
        warmup=args.warmup or 0,
        seconds=args.seconds,
        cpu=args.cpu,
    )
    print(json.dumps(record))
    return 0


if __name__ == "__main__":
    sys.exit(main())
