"""Energy per inference from two sources, kept apart and labelled (SPEC.md, Task 10.3).

1. **Vivado's estimate**: the PL's dynamic power from ``report_power`` (vectorless, made
   without simulation activity), as Phase 8's gate saved it in ``<results>/hw/impl.json``,
   times the accelerator's time per window, ``cycles_total`` at the PL clock (the median
   for the largest trained profile in ``<results>/board/board_bench.json``). It covers the
   PL only, while it computes.
2. **The board, measured** with an inline USB power meter (HUMAN): the whole board at its
   USB input, so the PS, memory, Ethernet and regulators are in every reading. The HUMAN
   writes ``<results>/board/power_manual.json``::

       {
         "meter": {"model": "<make and model>", "resolution_w": 0.001, "notes": ""},
         "repeat_s": 60,
         "watts": {
           "idle":  [<mean W>, <mean W>, <mean W>],
           "fpga":  [<mean W>, <mean W>, <mean W>],
           "c":     [<mean W>, <mean W>, <mean W>],
           "numpy": [<mean W>, <mean W>, <mean W>]
         }
       }

   Each value is the mean power over one run of ``python -m board.benchmark --soak S
   --target T`` with S at least 60 s: ``idle`` with the bitstream loaded and nothing
   running, ``fpga`` streaming through the accelerator, ``c`` and ``numpy`` streaming
   through a CPU baseline. At least three repeats each; ``numpy`` is optional. Those runs
   log their rate in ``<results>/board/soak.json``. Energy per inference is (P_active −
   P_idle) × the time per window while streaming, 1 / the median rate of that target's
   runs; the range uses the lowest and highest readings.

Writes ``<results>/energy.json`` with both blocks, each ``null`` with the reason when its
inputs are missing (R12: with the config hash, commit and seed).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from seizure.config import Config
from seizure.data.build import provenance
from seizure.eval.report import write_results

__all__ = ["EnergyError", "MIN_REPEATS", "MIN_REPEAT_S", "compute_energy", "write_energy"]

#: The spec's HUMAN step (Part C): at least 60 s each, three repeats.
MIN_REPEATS = 3
MIN_REPEAT_S = 60
REQUIRED = ("idle", "fpga", "c")
OPTIONAL = ("numpy",)
BOARD_LABEL = (
    "Board measurement: the whole PYNQ-Z2 at its USB input with an inline meter (PS, memory, "
    "Ethernet and regulators included), not the accelerator alone"
)
VIVADO_LABEL = (
    "Vivado estimate: PL dynamic power from report_power (vectorless, not measured) times "
    "the accelerator's cycles_total per window at the PL clock"
)


class EnergyError(ValueError):
    """``power_manual.json`` breaks the format or the spec's minimums."""


def _read(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def check_manual(record: dict[str, Any]) -> dict[str, list[float]]:
    """The readings of ``power_manual.json`` by target; :class:`EnergyError` if any
    required part is missing, too short or not a positive number."""
    meter = record.get("meter") or {}
    problems = []
    if not str(meter.get("model", "")).strip() or "<" in str(meter.get("model", "")):
        problems.append("meter.model is not filled in")
    resolution = meter.get("resolution_w")
    if not isinstance(resolution, int | float) or resolution <= 0:
        problems.append("meter.resolution_w must be a positive number of watts")
    repeat_s = record.get("repeat_s")
    if not isinstance(repeat_s, int | float) or repeat_s < MIN_REPEAT_S:
        problems.append(f"repeat_s must be at least {MIN_REPEAT_S}")
    watts = record.get("watts") or {}
    readings: dict[str, list[float]] = {}
    for target in (*REQUIRED, *OPTIONAL):
        values = watts.get(target)
        if values is None and target in OPTIONAL:
            continue
        ok = (
            isinstance(values, list)
            and len(values) >= MIN_REPEATS
            and all(isinstance(v, int | float) and math.isfinite(v) and v > 0 for v in values)
        )
        if not ok:
            problems.append(f"watts.{target} needs at least {MIN_REPEATS} positive readings")
        else:
            readings[target] = [float(v) for v in values]
    unknown = set(watts) - set(REQUIRED) - set(OPTIONAL)
    if unknown:
        problems.append(f"watts has unknown targets {sorted(unknown)}")
    if problems:
        raise EnergyError("power_manual.json: " + "; ".join(problems))
    return readings


def _median_row(bench: dict[str, Any], metric: str, n: int) -> float | None:
    for row in bench.get("rows", []):
        if (row["metric"], row["n_channels"], row["statistic"]) == (metric, n, "median"):
            return float(row["value"])
    return None


def _largest_trained(bench: dict[str, Any]) -> int | None:
    trained = [s["n_channels"] for s in bench.get("sources", []) if s.get("profile") == "trained"]
    return max(trained) if trained else None


def vivado_block(
    impl: dict[str, Any] | None, bench: dict[str, Any] | None
) -> tuple[dict[str, Any] | None, str | None]:
    if impl is None:
        return None, "no hw/impl.json: run make bitstream (Phase 8)"
    power = impl.get("power") or {}
    pl_w = power.get("pl_dynamic_w")
    if pl_w is None:
        return None, "hw/impl.json has no PL dynamic power"
    values = power.get("values") or {}
    block: dict[str, Any] = {
        "label": VIVADO_LABEL,
        "pl_dynamic_w": pl_w,
        "dynamic_w": values.get("Dynamic (W)"),
        "ps7_w": values.get("PS7"),
        "total_on_chip_w": values.get("Total On-Chip Power (W)"),
        "confidence": values.get("Confidence Level"),
        "n_channels": None,
        "ip_time_us": None,
        "energy_per_inference_uj": None,
    }
    n = None if bench is None else _largest_trained(bench)
    if n is not None:
        ip_us = _median_row(bench, "ip_total", n)
        if ip_us is not None:
            block.update(
                {"n_channels": n, "ip_time_us": ip_us, "energy_per_inference_uj": pl_w * ip_us}
            )
    return block, None


def board_block(
    manual: dict[str, Any] | None, soak: dict[str, Any] | None
) -> tuple[dict[str, Any] | None, str | None]:
    if manual is None:
        return None, "no board/power_manual.json: the HUMAN power measurement (Task 10.3)"
    readings = check_manual(manual)
    if soak is None:
        return None, "no board/soak.json: run python -m board.benchmark --soak on the board"
    rates: dict[str, list[float]] = {}
    for run in soak.get("runs", []):
        rates.setdefault(run["target"], []).append(float(run["windows_per_s"]))
    idle = readings["idle"]
    targets = {}
    for target, active in readings.items():
        if target == "idle":
            continue
        if not rates.get(target):
            raise EnergyError(f"soak.json has no {target} run, so no rate for its readings")
        rate = float(np.median(rates[target]))
        t_us = 1e6 / rate
        delta = float(np.mean(active) - np.mean(idle))
        low, high = min(active) - max(idle), max(active) - min(idle)
        targets[target] = {
            "active_w": _stats(active),
            "delta_w": delta,
            "delta_range_w": [low, high],
            "windows_per_s": rate,
            "soak_runs": len(rates[target]),
            "time_per_window_us": t_us,
            "energy_per_inference_uj": delta * t_us,
            "energy_range_uj": [low * t_us, high * t_us],
        }
    block = {
        "label": BOARD_LABEL,
        "meter": manual["meter"],
        "repeat_s": manual["repeat_s"],
        "idle_w": _stats(idle),
        "targets": targets,
    }
    return block, None


def _stats(values: list[float]) -> dict[str, float | int]:
    return {
        "mean": float(np.mean(values)),
        "min": float(min(values)),
        "max": float(max(values)),
        "n": len(values),
    }


def compute_energy(cfg: Config, impl_path: Path | None = None) -> dict[str, Any]:
    """Both blocks from the files under ``<results>``; see the module docstring.
    ``impl_path`` (default ``<results>/hw/impl.json``) is Phase 8's record, which the
    hardware build writes under its own config's results (decisions D94)."""
    results = Path(cfg.paths.results)
    impl = _read(impl_path or results / "hw" / "impl.json")
    bench = _read(results / "board" / "board_bench.json")
    vivado, why_vivado = vivado_block(impl, bench)
    board, why_board = board_block(
        _read(results / "board" / "power_manual.json"), _read(results / "board" / "soak.json")
    )
    missing = [why for why in (why_vivado, why_board) if why]
    return {
        **provenance(cfg),
        "task": "SPEC.md Task 10.3",
        "vivado_estimate": vivado,
        "board_measurement": board,
        "missing": missing,
    }


def write_energy(cfg: Config, impl_path: Path | None = None) -> dict[str, Any]:
    record = compute_energy(cfg, impl_path)
    write_results(Path(cfg.paths.results) / "energy.json", record)
    return record
