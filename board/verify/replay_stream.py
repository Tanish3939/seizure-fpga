"""Replay a patient's test stream on the board and on the ARM (SPEC.md, Task 9.4).

    cd /home/xilinx/seizure
    python3 -m board.verify.replay_stream streams/chb06_fold0.npy

A stream is three files that ``seizure export-stream`` writes on the host, with one stem:

- ``<stem>.npy``: raw int16 windows ``(windows, channels, 512)``, every window of each
  recording segment the fold's test block touches, from the segment's start, so that the
  filter, reset where each segment starts, follows the host's filtered cache exactly;
- ``<stem>.json``: which windows start a segment (``RESET_FILTER``), which belong to the
  test block (``scored``), where alarm smoothing restarts among those (``breaks``), their
  end times, and the fold's alarm threshold and settings;
- ``<stem>.bin``: the fold's profile (Phase 5).

Every window goes through the accelerator in ``INFER`` and through the golden model on
the ARM (``board/_golden``: ``run_windows``, the vector generator's own function, with
the filter's NumPy backend). The two score series must be identical. On the test
windows the host's alarm logic (``board/_golden/alarms.py``, a copy of
``eval/alarms.py``) then turns each series into alarm times: smoothing with restarts at
the breaks, then the threshold and the refractory period.

Results: ``results/board/stream_<stem>.npz`` (both score series, the accelerator's cycle
counts and call times, the test-window mask and both alarm-time series) and
``stream_<stem>.json`` (counts, the first mismatch, the alarm times, provenance).
``seizure board-compare`` on the host checks them against the Phase 5 results.

The ARM's golden filter loops over samples in Python: about 15 ms a window on an Apple
M-series Mac, and far longer on the board's Cortex-A9, so a full stream takes hours
there. Run it under ``nohup`` and watch the progress lines. ``--limit`` replays the first
windows only, for a quick check; such a run is marked partial and computes no alarms.

Exit status 0 only if every stream's two score series and alarm times are identical.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):  # run as a file: make the board package importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from board._golden.alarms import raise_alarms, smooth  # noqa: E402
from board._golden.blob import unpack  # noqa: E402
from board._golden.vectors import FLAG_RESET_FILTER, run_windows  # noqa: E402
from board.driver.seizure_accel import (  # noqa: E402
    DEFAULT_TIMEOUT_S,
    WINDOW,
    AccelError,
    SeizureAccel,
)
from board.verify._common import (  # noqa: E402
    DEFAULT_OUT,
    DEFAULT_OVERLAY,
    DEPLOY_INFO,
    provenance,
    sha256_file,
    write_json,
)

GOLDEN_CHUNK = 32  # windows per golden call; the filter state carries across
#: The golden filter's backend: NumPy, the only one the board has (R11). The host tests
#: may switch to numba for speed; the two are tested equal (tests/golden).
GOLDEN_BACKEND: str | None = "numpy"


class StreamError(ValueError):
    """A stream's files are missing or do not agree with each other."""


def load_stream(path: Path) -> tuple[np.ndarray, dict[str, Any], bytes]:
    """The samples (memory-mapped), the metadata and the profile blob, checked."""
    path = Path(path)
    try:
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        blob = path.with_suffix(".bin").read_bytes()
        samples = np.load(path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise StreamError(f"{path}: {exc}") from exc
    expected = (int(meta["windows"]), int(meta["n_channels"]), WINDOW)
    if samples.dtype != np.int16 or samples.shape != expected:
        raise StreamError(f"{path}: {samples.dtype} {samples.shape}, expected int16 {expected}")
    for name, record in (("samples", meta["samples"]), ("profile", meta["profile"])):
        target = path if name == "samples" else path.with_suffix(".bin")
        if sha256_file(target) != record["sha256"]:
            raise StreamError(f"{target}: SHA-256 differs from {path.with_suffix('.json').name}")
    return samples, meta, blob


def _mask(runs: list[list[int]], n: int) -> np.ndarray:
    mask = np.zeros(n, dtype=bool)
    for a, b in runs:
        mask[a:b] = True
    return mask


def golden_scores(
    profile: Any, samples: np.ndarray, flags: np.ndarray, progress: int = 0, label: str = ""
) -> np.ndarray:
    """The golden model's scores, window by window in chunks, the filter state carried.
    With ``progress``, a line on stderr about every ``progress`` windows."""
    out = np.empty(len(flags), dtype=np.int64)
    state = None
    for a in range(0, len(flags), GOLDEN_CHUNK):
        b = min(a + GOLDEN_CHUNK, len(flags))
        expected, state = run_windows(
            profile, np.asarray(samples[a:b]), flags[a:b], state=state, backend=GOLDEN_BACKEND
        )
        out[a:b] = expected.score
        if progress and b // progress > a // progress:
            print(f"{label}: ARM golden {b}/{len(flags)}", file=sys.stderr, flush=True)
    return out


def alarm_times(scores: np.ndarray, meta: dict[str, Any], scored: np.ndarray) -> np.ndarray:
    """The host's alarm logic on the test windows (Task 2.1)."""
    settings = meta["alarms"]
    breaks = np.zeros(int(scored.sum()), dtype=bool)
    breaks[np.asarray(meta["breaks"], dtype=np.int64)] = True
    smoothed = smooth(scores[scored].astype(np.float64), breaks, int(settings["smooth_windows"]))
    t_end = np.asarray(meta["t_end"], dtype=np.float64)
    return raise_alarms(
        t_end, smoothed, float(settings["threshold"]), float(settings["refractory_s"])
    )


def replay(
    acc: SeizureAccel,
    path: Path,
    stream: tuple[np.ndarray, dict[str, Any], bytes],
    limit: int | None,
    progress: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Every window of one stream (``load_stream``'s result) on the board and the ARM."""
    samples, meta, blob = stream
    n_total = int(meta["windows"])
    n = n_total if limit is None else min(limit, n_total)
    flags = np.zeros(n, dtype=np.int64)
    resets = np.asarray(meta["reset"], dtype=np.int64)
    flags[resets[resets < n]] = FLAG_RESET_FILTER
    acc.load_profile(blob)
    board = np.empty(n, dtype=np.int64)
    cycles = np.zeros(n, dtype=np.uint32)
    call_ns = np.empty(n, dtype=np.int64)
    began = time.monotonic()
    for k in range(n):
        board[k] = acc.infer(np.asarray(samples[k]), reset=bool(flags[k]))
        cycles[k] = acc.last.get("cycles_compute", 0)
        call_ns[k] = acc.last["elapsed_ns"]
        if progress and (k + 1) % progress == 0:
            print(f"{path.stem}: board {k + 1}/{n}", file=sys.stderr, flush=True)
    board_s = time.monotonic() - began
    began = time.monotonic()
    golden = golden_scores(unpack(blob), samples[:n], flags, progress, path.stem)
    golden_s = time.monotonic() - began
    differ = np.flatnonzero(board != golden)
    full = n == n_total
    scored = _mask(meta["scored"], n_total)[:n]
    if full:
        alarms_board = alarm_times(board, meta, scored)
        alarms_golden = alarm_times(golden, meta, scored)
    else:
        alarms_board = alarms_golden = np.zeros(0)
    exact = differ.size == 0 and np.array_equal(alarms_board, alarms_golden)
    first = None
    if differ.size:
        k = int(differ[0])
        first = {"window": k, "board": int(board[k]), "golden": int(golden[k])}
    summary = {
        "stream": path.stem,
        "case": meta["case"],
        "fold": meta["fold"],
        "windows": n,
        "full": full,
        "scored_windows": int(scored.sum()),
        "exact_windows": int(n - differ.size),
        "mismatches": int(differ.size),
        "first_mismatch": first,
        "alarm_times": [float(t) for t in alarms_board] if full else None,
        "alarms_equal": bool(np.array_equal(alarms_board, alarms_golden)) if full else None,
        "passed": bool(exact and full),
        "profile_id": acc.profile["profile_id"] if acc.profile else None,
        "samples_sha256": meta["samples"]["sha256"],
        "profile_sha256": meta["profile"]["sha256"],
        "cycles_compute": {"min": int(cycles.min()), "max": int(cycles.max())} if n else None,
        "call_us": {
            "median": float(np.median(call_ns) / 1000) if n else None,
            "max": float(call_ns.max() / 1000) if n else None,
        },
        "seconds": {"board": round(board_s, 3), "golden": round(golden_s, 3)},
    }
    arrays = {
        "board_scores": board.astype(np.int32),
        "golden_scores": golden.astype(np.int32),
        "cycles_compute": cycles,
        "call_ns": call_ns,
        "scored": scored,
        "alarm_times_board": np.asarray(alarms_board, dtype=np.float64),
        "alarm_times_golden": np.asarray(alarms_golden, dtype=np.float64),
    }
    return summary, arrays


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("streams", nargs="+", type=Path, metavar="STREAM.npy")
    ap.add_argument("--overlay", default=DEFAULT_OVERLAY)
    ap.add_argument("--out", type=Path, default=Path(DEFAULT_OUT))
    ap.add_argument("--deploy-info", default=DEPLOY_INFO)
    ap.add_argument("--timeout-ms", type=float, default=DEFAULT_TIMEOUT_S * 1000)
    ap.add_argument("--limit", type=int, default=None, help="replay only the first N windows")
    ap.add_argument("--progress", type=int, default=1000, help="report every N windows (0: never)")
    args = ap.parse_args(argv)
    try:
        streams = [load_stream(p) for p in args.streams]
    except (StreamError, KeyError) as exc:
        print(f"replay_stream: {exc}", file=sys.stderr)
        return 2
    passed = True
    accels: dict[int, SeizureAccel] = {}
    for path, stream in zip(args.streams, streams, strict=True):
        n_ch = int(stream[1]["n_channels"])
        if n_ch not in accels:
            for other in accels.values():
                other.close()
            accels = {n_ch: SeizureAccel(args.overlay, n_ch, timeout_s=args.timeout_ms / 1000)}
        acc = accels[n_ch]
        try:
            summary, arrays = replay(acc, path, stream, args.limit, args.progress)
        except AccelError as exc:  # a timeout or a failed call: the board cannot go on
            record = {"stream": path.stem, "passed": False, "full": False, "aborted": str(exc)}
            write_json(
                args.out / f"stream_{path.stem}.json",
                {**record, **provenance(args.overlay, acc.params, args.deploy_info)},
            )
            print(f"replay_stream: {path.stem}: aborted: {exc}", file=sys.stderr)
            passed = False
            break
        summary.update(provenance(args.overlay, acc.params, args.deploy_info))
        args.out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out / f"stream_{path.stem}.npz", **arrays)
        write_json(args.out / f"stream_{path.stem}.json", summary)
        passed &= summary["passed"]
        state = "PASS" if summary["passed"] else ("PARTIAL" if not summary["full"] else "FAIL")
        print(
            f"{path.stem}: {summary['exact_windows']}/{summary['windows']} windows equal, "
            f"alarms {summary['alarm_times']}  {state}"
        )
    for acc in accels.values():
        acc.close()
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
