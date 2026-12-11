"""Benchmark of the accelerator and the CPU baselines (SPEC.md, Tasks 10.2 and 10.3).

Run on the PYNQ-Z2 from the deploy folder, after ``make -C cpu_baseline test``::

    python -m board.benchmark                           # the benchmark
    python -m board.benchmark --soak 60 --target fpga   # stream 60 s for a power reading

**Settings.** The protocol is the spec's, so it lives here (decisions D74, D92): channel
counts 1, 2, 4 and 8, 1,000 timed calls after 50 warm-up calls, and the CPU baselines on
core 1 (core 0 takes the OS's interrupts). ``--channels``, ``--windows``, ``--warmup`` and
``--cpu`` change them for a trial run. The evaluation hop (``data.eval_hop_s``) and the
accelerator's clock (``hw.clock_mhz``) come from the config that ``make deploy`` writes
into ``deploy_info.json``.

**Profiles.** Trained profiles come from the deployed vector sets (``vectors/*/
profile.bin``), ``profiles/*.bin`` and ``--profile``. A channel count with no trained
profile gets a timing-only one derived from the trained profile with the most channels:
conv1 keeps the weights of its first n input channels, everything else stays (decisions
D92). Its scores mean nothing, but every shape, so every loop, is that of an n-channel
model; ``--trained-only`` skips such counts instead. H1 allows 2, 4, 6 and 8 channels, so
a count of 1 is skipped with that reason.

**Windows.** The windows of the profile's vector set (else of the largest set), first n
channels, cycled. The first call resets the filter and the state carries on, as when
streaming. The accelerator, the C baseline and the NumPy golden model see the same
windows in the same order, so the sums of their scores must agree; the results say
whether they do.

**What is timed,** for each channel count, ``windows`` calls after ``warmup`` calls:

- the accelerator's ``cycles_compute`` and ``cycles_total`` (H1), also in µs at the PL
  clock that PYNQ reports (``pynq.Clocks.fclk0_mhz``; else ``hw.clock_mhz``, so labelled);
- ``SeizureAccel.infer()`` end to end with ``time.perf_counter_ns()``: Python, the
  register writes, both DMA transfers and the wait;
- the C baseline (``cpu_baseline/build/cnn_int bench``) and the NumPy golden model
  (:mod:`board.benchmark.cpu_numpy`) per window, each in its own process pinned to one
  core: thread CPU time and wall time;
- sustained throughput: ``windows`` more calls back to back, timed as a whole.

Once, on the largest trained profile: ``load_profile``, end to end and in cycles. Then the
real-time margin: the evaluation hop over the p99 end-to-end time of each channel count.
First of all, ``cnn_int test`` compares the C baseline with every deployed vector set
(``results/board/cpu_baseline.json``).

**Results** (R12: with the overlay, the deploy record, the config hash, commit and seed):

- ``results/board_bench.csv`` (Definition of done 5): one row per metric, channel count
  and statistic (median, p95, p99, mean, min, max, count, or a single value);
- ``results/board/board_bench.json``: the same rows, every timed sample, the settings,
  the profiles used and the machine.

**Soak** (Task 10.3, for the HUMAN's power meter): ``--soak S --target T`` loads the
overlay, then for S seconds streams windows through the accelerator (``fpga``), the C
baseline (``c``) or the NumPy model (``numpy``), or does nothing (``idle``: the bitstream
loaded, the CPUs idle). Each run is appended to ``results/board/soak.json`` with its rate,
which the energy figures use as the time per window.

Exit status: 0 done, every C comparison exact and every score sum in agreement; 1 done
with a mismatch; 2 an error. Standard library, NumPy and ``pynq`` only (R11).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from board._golden.arch import ALLOWED_N_CHANNELS
from board._golden.blob import BlobError, Profile, pack, unpack
from board.benchmark.cpu_numpy import ONE_THREAD_ENV, read_windows
from board.driver.seizure_accel import DEFAULT_TIMEOUT_S, SeizureAccel, read_overlay_params
from board.verify._common import (
    DEFAULT_OVERLAY,
    DEPLOY_INFO,
    provenance,
    utc_now,
    write_json,
)

__all__ = ["BenchError", "Source", "derive_profile", "main", "summarize"]

DEFAULT_CSV = "results/board_bench.csv"
DEFAULT_JSON = "results/board/board_bench.json"
DEFAULT_C_JSON = "results/board/cpu_baseline.json"
DEFAULT_SOAK = "results/board/soak.json"
DEFAULT_C_BIN = "cpu_baseline/build/cnn_int"
#: Task 10.2's protocol (decisions D74, D92); the command line can change it for a trial.
PROTOCOL: dict[str, Any] = {"channels": [1, 2, 4, 8], "windows": 1000, "warmup": 50, "cpu": 1}
STATS = ("median", "p95", "p99", "mean", "min", "max", "count")
CSV_FIELDS = ("metric", "n_channels", "statistic", "value", "unit", "profile")
TARGETS = ("idle", "fpga", "c", "numpy")


class BenchError(RuntimeError):
    """The benchmark cannot run: a setting, a profile, a file or a baseline is missing."""


@dataclass
class Source:
    """A profile to time and the windows to feed it."""

    n_channels: int
    blob: bytes
    profile_id: int
    kind: str  # "trained" or "timing-only"
    origin: str
    windows: np.ndarray  # int16 (n_windows, n_channels, 512)
    input_origin: str

    def describe(self) -> dict[str, Any]:
        return {
            "n_channels": self.n_channels,
            "profile_id": self.profile_id,
            "profile": self.kind,
            "origin": self.origin,
            "input": self.input_origin,
            "input_windows": int(len(self.windows)),
        }


# ------------------------------------------------------------------------------ inputs


def load_settings(deploy_info: dict[str, Any] | None, args: argparse.Namespace) -> dict[str, Any]:
    """:data:`PROTOCOL` with the command line's changes, plus the hop and the clock from
    the config in ``deploy_info.json``."""
    config = (deploy_info or {}).get("config")
    try:
        hop_s = float(config["data"]["eval_hop_s"])
        clock_mhz = float(config["hw"]["clock_mhz"])
    except (KeyError, TypeError, ValueError) as exc:
        raise BenchError(
            "deploy_info.json holds no config with data.eval_hop_s and hw.clock_mhz: "
            "run make deploy from a Phase 10 checkout"
        ) from exc
    settings = dict(PROTOCOL)
    for key in PROTOCOL:
        value = getattr(args, key, None)
        if value is not None:
            settings[key] = value
    settings["channels"] = [int(n) for n in settings["channels"]]
    for key in ("windows", "warmup", "cpu"):
        settings[key] = int(settings[key])
    if settings["windows"] < 1 or settings["warmup"] < 0 or settings["cpu"] < 0:
        raise BenchError(f"windows must be at least 1, warmup and cpu at least 0: {settings}")
    changed = {k: settings[k] for k in PROTOCOL if settings[k] != PROTOCOL[k]}
    return {**settings, "eval_hop_s": hop_s, "clock_mhz": clock_mhz, "changed": changed}


def find_profiles(root: Path, extra: list[Path]) -> list[tuple[Path, bytes, Profile, Path | None]]:
    """Every trained profile: ``(file, blob, profile, input.bin of its vector set or None)``,
    vector sets first, each group by path."""
    found = []
    for path in sorted(root.glob("vectors/*/profile.bin")):
        found.append((path, path.parent / "input.bin"))
    for path in [*sorted(root.glob("profiles/*.bin")), *extra]:
        found.append((Path(path), None))
    out = []
    for path, inputs in found:
        data = path.read_bytes()
        try:
            profile = unpack(data)
        except BlobError as exc:
            raise BenchError(f"{path} is not a valid profile: {exc}") from exc
        if inputs is not None and not inputs.is_file():
            inputs = None
        out.append((path, data, profile, inputs))
    return out


def derive_profile(profile: Profile, n_channels: int) -> Profile:
    """A timing-only profile for ``n_channels``: conv1 keeps the weights of its first
    ``n_channels`` input channels; every other field stays (decisions D92)."""
    if not 0 < n_channels <= profile.n_channels:
        raise ValueError(f"cannot derive {n_channels} channels from {profile.n_channels}")
    w1 = np.asarray(profile.weights[0])[:, :n_channels, :]
    return Profile(
        profile.profile_id,
        n_channels,
        profile.arch_id,
        profile.input_shift,
        profile.shifts,
        profile.default_alert_thresh,
        profile.filter_coeffs,
        (w1, *profile.weights[1:]),
        profile.biases,
    )


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def choose_sources(
    found: list[tuple[Path, bytes, Profile, Path | None]],
    channels: list[int],
    root: Path,
    *,
    trained_only: bool = False,
) -> tuple[list[Source], list[dict[str, Any]]]:
    """One :class:`Source` per channel count that can run, and the skipped counts."""
    sets = [(p, inputs) for p, _, prof, inputs in found if inputs is not None]
    sets.sort(key=lambda item: -item[1].stat().st_size)  # the largest set first
    sources, skipped = [], []
    for n in channels:
        if n not in ALLOWED_N_CHANNELS:
            skipped.append({"n_channels": n, "reason": f"H1 allows {ALLOWED_N_CHANNELS} channels"})
            continue
        trained = [item for item in found if item[2].n_channels == n]
        trained.sort(key=lambda item: item[3] is None)  # one with its own windows first
        if trained:
            path, blob, profile, inputs = trained[0]
            kind, origin = "trained", _rel(path, root)
        elif trained_only or not found:
            skipped.append({"n_channels": n, "reason": "no trained profile"})
            continue
        else:
            path, _, parent, inputs = max(found, key=lambda item: item[2].n_channels)
            if parent.n_channels < n:
                skipped.append({"n_channels": n, "reason": f"no profile has {n} channels or more"})
                continue
            profile = derive_profile(parent, n)
            blob = pack(profile)
            kind = "timing-only"
            origin = f"{_rel(path, root)}, conv1 input channels 0-{n - 1}"
        windows_file = inputs
        if windows_file is None:
            wide = [inp for p, inp in sets if unpack(p.read_bytes()).n_channels >= n]
            if not wide:
                skipped.append({"n_channels": n, "reason": "no vector set to take windows from"})
                continue
            windows_file = wide[0]
        width = unpack(windows_file.with_name("profile.bin").read_bytes()).n_channels
        windows = read_windows(windows_file, width)[:, :n, :]
        sources.append(
            Source(
                n,
                blob,
                profile.profile_id,
                kind,
                origin,
                np.ascontiguousarray(windows),
                f"{_rel(windows_file, root)}, channels 0-{n - 1}",
            )
        )
    return sources, skipped


def write_inputs(source: Source, directory: Path) -> tuple[Path, Path]:
    """The source's blob and windows as files, for the CPU baselines (H4, H3)."""
    directory.mkdir(parents=True, exist_ok=True)
    blob = directory / f"profile_{source.n_channels}.bin"
    blob.write_bytes(source.blob)
    windows = directory / f"input_{source.n_channels}.bin"
    np.ascontiguousarray(source.windows.transpose(0, 2, 1)).astype("<i2").tofile(windows)
    return blob, windows


# ------------------------------------------------------------------------------ timing


def summarize(values: Any) -> dict[str, float | int]:
    """Median, p95, p99 (NumPy's linear interpolation), mean, min, max and count."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        raise BenchError("nothing to summarise")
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


def pl_clock_mhz(nominal: float) -> tuple[float, str]:
    """The PL clock PYNQ reports for FCLK0, else the config's (labelled)."""
    try:
        import pynq  # on the board only (R11)

        clocks = getattr(pynq, "Clocks", None)
        if clocks is not None:
            return float(clocks.fclk0_mhz), "pynq.Clocks.fclk0_mhz"
    except Exception:  # noqa: BLE001 - any failure falls back to the config's clock
        pass
    return float(nominal), "hw.clock_mhz (PYNQ reported no clock)"


def time_accel(
    overlay: Path, source: Source, windows: int, warmup: int, timeout_s: float
) -> dict[str, Any]:
    """Per-call cycles and end-to-end time, then the back-to-back rate."""
    x = source.windows
    wall, compute, total = [], [], []
    score_sum = 0
    with SeizureAccel(overlay, source.n_channels, timeout_s=timeout_s) as acc:
        acc.load_profile(source.blob)
        cycles_total = acc.offsets["cycles_total"]
        for k in range(warmup + windows):
            window = x[k % len(x)]
            t0 = time.perf_counter_ns()
            score = acc.infer(window, reset=k == 0)
            t1 = time.perf_counter_ns()
            score_sum += score
            if k >= warmup:
                wall.append(t1 - t0)
                compute.append(int(acc.last["cycles_compute"]))
                total.append(int(acc.ip.read(cycles_total)))
        t0 = time.perf_counter_ns()
        for k in range(windows):
            acc.infer(x[k % len(x)])
        elapsed = time.perf_counter_ns() - t0
    return {
        "wall_ns": wall,
        "cycles_compute": compute,
        "cycles_total": total,
        "score_sum": score_sum,
        "sustained": {"windows": windows, "elapsed_ns": elapsed},
    }


def time_load(
    overlay: Path, source: Source, windows: int, warmup: int, timeout_s: float
) -> dict[str, Any]:
    """``load_profile`` end to end and its ``cycles_total``."""
    wall, total = [], []
    with SeizureAccel(overlay, source.n_channels, timeout_s=timeout_s) as acc:
        cycles_total = acc.offsets["cycles_total"]
        for k in range(warmup + windows):
            t0 = time.perf_counter_ns()
            acc.load_profile(source.blob)
            t1 = time.perf_counter_ns()
            if k >= warmup:
                wall.append(t1 - t0)
                total.append(int(acc.ip.read(cycles_total)))
    return {"wall_ns": wall, "cycles_total": total, "blob_bytes": len(source.blob)}


def _run_json(command: list[str], what: str, **kwargs: Any) -> dict[str, Any]:
    done = subprocess.run(command, capture_output=True, text=True, check=False, **kwargs)
    if done.returncode != 0:
        raise BenchError(f"{what} failed (exit {done.returncode}): {done.stderr.strip()}")
    try:
        return json.loads(done.stdout)
    except ValueError as exc:
        raise BenchError(f"{what} printed no JSON: {done.stdout[:200]!r}") from exc


def run_c(c_bin: Path, args: list[str]) -> dict[str, Any]:
    return _run_json([str(c_bin), *args], f"{c_bin} {args[0]}")


#: The folder that holds the ``board`` package: the deploy folder on the board.
PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def run_numpy(root: Path, args: list[str]) -> dict[str, Any]:
    path = os.pathsep.join(p for p in (str(PACKAGE_ROOT), os.environ.get("PYTHONPATH")) if p)
    env = {**os.environ, **ONE_THREAD_ENV, "PYTHONPATH": path}
    command = [sys.executable, "-m", "board.benchmark.cpu_numpy", *args]
    return _run_json(command, "the NumPy baseline", cwd=root, env=env)


def c_check(c_bin: Path, root: Path) -> dict[str, Any]:
    """``cnn_int test`` on every deployed vector set (Task 10.1's exactness)."""
    sets = sorted(str(p.parent) for p in root.glob("vectors/*/meta.json"))
    if not sets:
        raise BenchError(f"no vector sets under {root / 'vectors'}")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "c.json"
        done = subprocess.run(
            [str(c_bin), "test", "--json", str(out), *sets],
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode not in (0, 1) or not out.is_file():
            raise BenchError(f"{c_bin} test failed (exit {done.returncode}): {done.stderr.strip()}")
        record = json.loads(out.read_text(encoding="utf-8"))
    record["stdout"] = done.stdout.splitlines()
    return record


def machine(cpu: int) -> dict[str, Any]:
    info: dict[str, Any] = {
        "node": platform.node(),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cpus": os.cpu_count(),
    }
    base = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq")
    for key, name in (("cpu_khz", "scaling_cur_freq"), ("cpu_governor", "scaling_governor")):
        try:
            info[key] = (base / name).read_text(encoding="ascii").strip()
        except OSError:
            info[key] = None
    return info


# ----------------------------------------------------------------------------- results


def stat_rows(metric: str, n: int, unit: str, values: Any, kind: str) -> list[dict[str, Any]]:
    s = summarize(values)
    return [
        {
            "metric": metric,
            "n_channels": n,
            "statistic": key,
            "value": s[key],
            "unit": "windows" if key == "count" else unit,
            "profile": kind,
        }
        for key in STATS
    ]


def value_row(metric: str, n: int, value: float, unit: str, kind: str) -> dict[str, Any]:
    return {
        "metric": metric,
        "n_channels": n,
        "statistic": "value",
        "value": float(value),
        "unit": unit,
        "profile": kind,
    }


def _fmt(value: float | int) -> str:
    if isinstance(value, int) or float(value).is_integer():
        return str(int(value))
    return f"{value:.3f}"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "value": _fmt(row["value"])})
    os.replace(tmp, path)


def channel_rows(
    source: Source,
    ip: dict[str, Any],
    c: dict[str, Any],
    npy: dict[str, Any],
    mhz: float,
    hop_s: float,
) -> list[dict[str, Any]]:
    n, kind = source.n_channels, source.kind
    us = 1e-3
    rows = []
    rows += stat_rows("ip_cycles_compute", n, "cycles", ip["cycles_compute"], kind)
    rows += stat_rows("ip_compute", n, "us", np.asarray(ip["cycles_compute"]) / mhz, kind)
    rows += stat_rows("ip_cycles_total", n, "cycles", ip["cycles_total"], kind)
    rows += stat_rows("ip_total", n, "us", np.asarray(ip["cycles_total"]) / mhz, kind)
    rows += stat_rows("infer_end_to_end", n, "us", np.asarray(ip["wall_ns"]) * us, kind)
    rows += stat_rows("c_cpu", n, "us", np.asarray(c["cpu_ns"]) * us, kind)
    rows += stat_rows("c_wall", n, "us", np.asarray(c["wall_ns"]) * us, kind)
    rows += stat_rows("numpy_cpu", n, "us", np.asarray(npy["cpu_ns"]) * us, kind)
    rows += stat_rows("numpy_wall", n, "us", np.asarray(npy["wall_ns"]) * us, kind)
    sustained = ip["sustained"]
    rate = sustained["windows"] * 1e9 / sustained["elapsed_ns"]
    rows.append(value_row("throughput", n, rate, "windows/s", kind))
    p99_us = summarize(np.asarray(ip["wall_ns"]) * us)["p99"]
    rows.append(value_row("realtime_margin", n, hop_s * 1e6 / p99_us, "x", kind))
    return rows


# -------------------------------------------------------------------------------- main


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m board.benchmark", description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("."), help="the deploy folder")
    ap.add_argument("--overlay", type=Path, default=None, help=f"default: {DEFAULT_OVERLAY}")
    ap.add_argument("--deploy-info", type=Path, default=None, help=f"default: {DEPLOY_INFO}")
    ap.add_argument("--profile", type=Path, action="append", default=[], help="another profile")
    ap.add_argument("--channels", type=int, nargs="+", default=None)
    ap.add_argument("--windows", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--cpu", type=int, default=None, help="the core of the CPU baselines")
    ap.add_argument("--trained-only", action="store_true", help="no timing-only profiles")
    ap.add_argument("--c-baseline", type=Path, default=None, help=f"default: {DEFAULT_C_BIN}")
    ap.add_argument("--timeout-ms", type=float, default=DEFAULT_TIMEOUT_S * 1000)
    ap.add_argument("--csv", type=Path, default=None, help=f"default: {DEFAULT_CSV}")
    ap.add_argument("--json", type=Path, default=None, help=f"default: {DEFAULT_JSON}")
    ap.add_argument("--soak", type=int, default=None, metavar="SECONDS")
    ap.add_argument("--target", choices=TARGETS, default=None)
    return ap


def _paths(args: argparse.Namespace) -> dict[str, Path]:
    root = args.root
    return {
        "overlay": args.overlay or root / DEFAULT_OVERLAY,
        "deploy_info": args.deploy_info or root / DEPLOY_INFO,
        "c_bin": args.c_baseline or root / DEFAULT_C_BIN,
        "csv": args.csv or root / DEFAULT_CSV,
        "json": args.json or root / DEFAULT_JSON,
        "c_json": root / DEFAULT_C_JSON,
        "soak": root / DEFAULT_SOAK,
    }


def _read_deploy_info(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def benchmark(args: argparse.Namespace) -> int:
    paths = _paths(args)
    root = args.root
    settings = load_settings(_read_deploy_info(paths["deploy_info"]), args)
    if not paths["c_bin"].is_file():
        raise BenchError(f"no C baseline at {paths['c_bin']}: run make -C cpu_baseline test first")
    params = read_overlay_params(paths["overlay"])
    record = provenance(paths["overlay"], params, paths["deploy_info"])
    timeout_s = args.timeout_ms / 1000
    windows, warmup, cpu = settings["windows"], settings["warmup"], settings["cpu"]

    check = c_check(paths["c_bin"], root)
    write_json(paths["c_json"], {**check, **record})
    print(f"C baseline against {len(check['sets'])} vector set(s): " + check["stdout"][-1])

    found = find_profiles(root, args.profile)
    sources, skipped = choose_sources(
        found, settings["channels"], root, trained_only=args.trained_only
    )
    if not sources:
        raise BenchError(f"no channel count can run: {skipped}")
    mhz, clock_source = pl_clock_mhz(settings["clock_mhz"])
    rows: list[dict[str, Any]] = []
    samples: dict[str, Any] = {}
    agree: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for source in sources:
            n = source.n_channels
            print(f"{n} channels ({source.kind} profile {source.profile_id}): ", end="", flush=True)
            blob, inputs = write_inputs(source, Path(tmp))
            ip = time_accel(paths["overlay"], source, windows, warmup, timeout_s)
            print("accelerator, ", end="", flush=True)
            timed = ["--windows", str(windows), "--warmup", str(warmup), "--cpu", str(cpu)]
            c = run_c(paths["c_bin"], ["bench", *timed, str(blob), str(inputs)])
            print("C, ", end="", flush=True)
            npy = run_numpy(root, [*timed, str(blob), str(inputs)])
            print("NumPy")
            rows += channel_rows(source, ip, c, npy, mhz, settings["eval_hop_s"])
            sums = {"accelerator": ip["score_sum"], "c": c["score_sum"], "numpy": npy["score_sum"]}
            agree[str(n)] = {**sums, "agree": len(set(sums.values())) == 1}
            samples[str(n)] = {
                "source": source.describe(),
                "accelerator": ip,
                "c": {k: v for k, v in c.items() if k not in ("filter_ns", "cnn_ns")},
                "c_split_ns": {"filter": c.get("filter_ns"), "cnn": c.get("cnn_ns")},
                "numpy": npy,
            }
    largest = max(
        (s for s in sources if s.kind == "trained"), key=lambda s: len(s.blob), default=None
    )
    load = None
    if largest is not None:
        load = time_load(paths["overlay"], largest, windows, warmup, timeout_s)
        n, kind = largest.n_channels, largest.kind
        rows += stat_rows("load_profile", n, "us", np.asarray(load["wall_ns"]) * 1e-3, kind)
        rows += stat_rows("load_profile_cycles_total", n, "cycles", load["cycles_total"], kind)
        rows += stat_rows("load_profile_ip", n, "us", np.asarray(load["cycles_total"]) / mhz, kind)

    exact = bool(check.get("passed"))
    agreed = all(v["agree"] for v in agree.values())
    write_csv(paths["csv"], rows)
    result = {
        **record,
        "task": "SPEC.md Task 10.2",
        "settings": settings,
        "clock": {"pl_mhz": mhz, "source": clock_source, "config_mhz": settings["clock_mhz"]},
        "machine": machine(cpu),
        "sources": [s.describe() for s in sources],
        "skipped": skipped,
        "c_baseline_exact": exact,
        "score_sums": agree,
        "scores_agree": agreed,
        "load_profile": None if load is None else {**load, "source": largest.describe()},
        "rows": rows,
        "samples": samples,
        "csv": str(paths["csv"]),
    }
    write_json(paths["json"], result)
    print(f"wrote {paths['csv']} and {paths['json']}")
    for item in skipped:
        print(f"skipped {item['n_channels']} channels: {item['reason']}")
    if not exact:
        print("C baseline: MISMATCH against the vectors (see cpu_baseline.json)")
    if not agreed:
        print(f"score sums disagree: {agree}")
    return 0 if exact and agreed else 1


def soak(args: argparse.Namespace) -> int:
    """Stream for ``--soak`` seconds through ``--target``; append the run to soak.json."""
    paths = _paths(args)
    root = args.root
    if args.target is None or args.soak <= 0:
        raise BenchError("--soak needs a duration above 0 and --target idle, fpga, c or numpy")
    settings = load_settings(_read_deploy_info(paths["deploy_info"]), args)
    found = find_profiles(root, args.profile)
    channels = sorted({prof.n_channels for _, _, prof, _ in found}, reverse=True)
    sources, _ = choose_sources(found, channels[:1], root, trained_only=True)
    if not sources:
        raise BenchError("no trained profile to stream with")
    source = sources[0]
    params = read_overlay_params(paths["overlay"])
    timeout_s = args.timeout_ms / 1000
    started = utc_now()
    with SeizureAccel(paths["overlay"], source.n_channels, timeout_s=timeout_s) as acc:
        acc.load_profile(source.blob)  # the bitstream stays loaded for every target
        if args.target == "idle":
            print(f"idle with the bitstream loaded for {args.soak} s: read the meter now")
            time.sleep(args.soak)
            run = {"windows": 0, "seconds": args.soak, "windows_per_s": 0.0}
        elif args.target == "fpga":
            print(f"streaming through the accelerator for {args.soak} s: read the meter now")
            x, k = source.windows, 0
            t0 = time.perf_counter_ns()
            end = t0 + int(args.soak * 1e9)
            while time.perf_counter_ns() < end:
                acc.infer(x[k % len(x)], reset=k == 0)
                k += 1
            elapsed = (time.perf_counter_ns() - t0) / 1e9
            run = {"windows": k, "seconds": elapsed, "windows_per_s": k / elapsed}
    if args.target in ("c", "numpy"):
        with tempfile.TemporaryDirectory() as tmp:
            blob, inputs = write_inputs(source, Path(tmp))
            soak_args = ["--seconds", str(args.soak), "--cpu", str(settings["cpu"])]
            print(f"streaming through the {args.target} baseline for {args.soak} s: read the meter")
            if args.target == "c":
                if not paths["c_bin"].is_file():
                    raise BenchError(f"no C baseline at {paths['c_bin']}")
                out = run_c(paths["c_bin"], ["soak", *soak_args, str(blob), str(inputs)])
            else:
                out = run_numpy(root, [*soak_args, str(blob), str(inputs)])
        run = {k: out[k] for k in ("windows", "seconds", "windows_per_s")}
    run.update(
        {
            "target": args.target,
            "requested_s": args.soak,
            "started_utc": started,
            "n_channels": source.n_channels,
            "profile_id": source.profile_id,
        }
    )
    try:
        log = json.loads(paths["soak"].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        log = {"task": "SPEC.md Task 10.3", "runs": []}
    log.update(provenance(paths["overlay"], params, paths["deploy_info"]))
    log["runs"].append(run)
    write_json(paths["soak"], log)
    print(
        f"{args.target}: {run['windows']} windows in {run['seconds']:.1f} s "
        f"({run['windows_per_s']:.1f} windows/s); logged in {paths['soak']}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return soak(args) if args.soak is not None else benchmark(args)
    except (BenchError, OSError, ValueError) as exc:
        print(f"board.benchmark: {exc}", file=sys.stderr)
        return 2
