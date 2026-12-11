"""The FP32 PyTorch model timed on the development PC (SPEC.md, Task 10.1, third bullet):
``seizure bench-host``.

For reference only, and labelled as a different machine: the board's numbers come from
``python -m board.benchmark``. The protocol is the board's (``board/benchmark/bench.py``:
channel counts 1, 2, 4 and 8 where the network can take them, 1,000 timed windows after
50 warm-up windows, decisions D92), with PyTorch on one thread and one window per call,
as the accelerator sees them. Each window is the network's input as training gives it,
the CNN input x8 as float32 (here from the sample vector set's samples, scaled by its
input shift without the filter, which changes nothing about the time).

The 8-channel network is a trained one where ``<results>/fp32/<variant>/`` has one (the
first ``model.pt`` by path); other counts use an untrained network of the same shape, as
does a run with none, which only times arithmetic. Writes ``<results>/bench_host.json``:
the per-window thread CPU time and wall time, their summaries (median, p95, p99, mean,
min, max, count), the machine and the versions (R12: with the config hash, commit, seed).
"""

from __future__ import annotations

import logging
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from seizure.config import Config
from seizure.data.build import provenance
from seizure.eval.report import write_results
from seizure.golden.arch import ALLOWED_N_CHANNELS
from seizure.models.cnn import SeizureNet1D

__all__ = ["PROTOCOL", "run_bench_host", "summarize"]

log = logging.getLogger(__name__)

#: The board benchmark's protocol (board/benchmark/bench.py, decisions D92).
PROTOCOL: dict[str, Any] = {"channels": [1, 2, 4, 8], "windows": 1000, "warmup": 50}
SAMPLE_SET = Path(__file__).resolve().parents[2] / "vectors" / "sample"


def summarize(values: Any) -> dict[str, float | int]:
    """The board benchmark's statistics: median, p95 and p99 (NumPy's linear
    interpolation), mean, min, max and count."""
    v = np.asarray(values, dtype=np.float64)
    median, p95, p99 = np.percentile(v, [50, 95, 99])
    return {
        "median": float(median),
        "p95": float(p95),
        "p99": float(p99),
        "mean": float(v.mean()),
        "min": float(v.min()),
        "max": float(v.max()),
        "count": int(v.size),
    }


def cpu_name() -> str:
    """The processor's name, as the OS reports it."""
    commands = (["sysctl", "-n", "machdep.cpu.brand_string"], ["lscpu"])
    for command in commands:
        try:
            out = subprocess.run(command, capture_output=True, text=True, check=False).stdout
        except OSError:
            continue
        if command[0] == "sysctl" and out.strip():
            return out.strip()
        for line in out.splitlines():
            if line.startswith("Model name:"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _windows(n_channels: int, sample: Path) -> np.ndarray:
    """float32 ``(n, n_channels, 512)``: the sample set's samples as x8 (no filter)."""
    meta_channels = 8
    raw = np.frombuffer((sample / "input.bin").read_bytes(), dtype="<i2")
    x16 = raw.reshape(-1, 512, meta_channels).transpose(0, 2, 1)[:, :n_channels, :]
    return np.clip(np.rint(x16 / 8.0), -128, 127).astype(np.float32)


def _model(cfg: Config, n_channels: int) -> tuple[SeizureNet1D, str]:
    found = sorted(Path(cfg.paths.results).glob(f"fp32/{cfg.model.variant}/*/fold_*/model.pt"))
    for path in found:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if int(saved.get("n_channels", -1)) == n_channels:
            model = SeizureNet1D(cfg.model.variant, n_channels)
            model.load_state_dict(saved["state_dict"])
            return model.eval(), str(path)
    torch.manual_seed(cfg.seed)
    return SeizureNet1D(cfg.model.variant, n_channels).eval(), "untrained (timing only)"


def time_model(
    model: SeizureNet1D, windows: np.ndarray, n: int, warmup: int
) -> dict[str, list[int]]:
    """Thread CPU and wall time of ``model.score`` on one window at a time."""
    x = torch.from_numpy(windows)
    wall, cpu = [], []
    with torch.inference_mode():
        for k in range(warmup + n):
            window = x[k % len(x)].unsqueeze(0)
            t0, c0 = time.perf_counter_ns(), time.thread_time_ns()
            model.score(window)
            c1, t1 = time.thread_time_ns(), time.perf_counter_ns()
            if k >= warmup:
                wall.append(t1 - t0)
                cpu.append(c1 - c0)
    return {"wall_ns": wall, "cpu_ns": cpu}


def run_bench_host(
    cfg: Config,
    *,
    windows: int = PROTOCOL["windows"],
    warmup: int = PROTOCOL["warmup"],
    channels: list[int] | None = None,
    sample: Path = SAMPLE_SET,
    out: Path | None = None,
) -> dict[str, Any]:
    """Time the FP32 network per window on this machine; write and return the record."""
    counts = PROTOCOL["channels"] if channels is None else channels
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        runs, skipped = [], []
        for n in counts:
            if n not in ALLOWED_N_CHANNELS:
                skipped.append(
                    {"n_channels": n, "reason": f"the network takes {ALLOWED_N_CHANNELS}"}
                )
                continue
            model, origin = _model(cfg, n)
            times = time_model(model, _windows(n, sample), windows, warmup)
            runs.append(
                {
                    "n_channels": n,
                    "model": origin,
                    "cpu_us": summarize(np.asarray(times["cpu_ns"]) / 1e3),
                    "wall_us": summarize(np.asarray(times["wall_ns"]) / 1e3),
                    "samples": times,
                }
            )
            log.info("FP32 %d channels: median %.1f µs CPU", n, runs[-1]["cpu_us"]["median"])
    finally:
        torch.set_num_threads(threads)
    record = {
        **provenance(cfg),
        "task": "SPEC.md Task 10.1, FP32 reference",
        "machine": {
            "label": "development PC, not the board",
            "cpu": cpu_name(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "threads": 1,
        },
        "protocol": {"windows": windows, "warmup": warmup, "channels": counts, "batch": 1},
        "what": "SeizureNet1D.score on one float32 window: the CNN only, no filter",
        "runs": runs,
        "skipped": skipped,
    }
    path = Path(cfg.paths.results) / "bench_host.json" if out is None else out
    write_results(path, record)
    return record
