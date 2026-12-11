"""Save a testbench run's match counts for the final report (SPEC.md, Task 10.5).

``make hls-host``, ``make hls-csim`` and ``make hls-cosim`` send the output of the
testbench (``hw/hls/tb/tb_seizure_accel.cpp``) to ``hw/build/<step>.log`` and then run
this script. It writes ``<results>/hw/<step>.json`` (R12), the links of the
bit-exactness chain golden -> C simulation -> co-simulation -> board that the report
reads.

    python hw/scripts/record_sim.py --step host --log hw/build/host.log --exit 0

Steps: ``host`` is the accelerator's C++ built by the host compiler with AMD's ap_int
headers (no Vitis: decisions D1, O1), ``csim`` Vitis HLS C simulation and ``cosim``
Vitis HLS RTL co-simulation. A log can hold the testbench's lines more than once; the
block that ends with the last summary line (``N checks, M mismatches: PASS``) is the
one saved. ``--exit`` is the simulation's exit status, kept in the record.

Exit status: 0 saved, 1 saved but the log has no summary line (the run is recorded as
failed), 2 an error.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

from seizure.config import load_config
from seizure.data.build import provenance
from seizure.eval.report import write_results

LABELS = {
    "host": (
        "C simulation on the development machine: the accelerator's C++ built by the host "
        "compiler with AMD's ap_int headers, not Vitis HLS"
    ),
    "csim": "Vitis HLS C simulation",
    "cosim": "Vitis HLS RTL co-simulation of the synthesised accelerator",
}
MODES = ("INFER", "DEBUG_TAP", "DEBUG_LAYERS", "FILTER_ONLY", "mixed modes")

SUMMARY = re.compile(r"^(\d+) checks, (\d+) mismatches: (PASS|FAIL)$")
PASS_LINE = re.compile(r"^(\S+)\s+(" + "|".join(MODES) + r")\s+(\d+) windows\s+(exact|MISMATCH)$")
SWAP_EACH = re.compile(r"^(\S+)\s+swap\s+(\d+) windows each way\s+(exact|MISMATCH)$")
SWAP_SETS = re.compile(r"^(\S+)\s+swap\s+(\S+) -> (\S+)\s+(exact|MISMATCH)$")
CYCLES = re.compile(r"^cycles_compute (\d+), cycles_total (\d+)")


class SimLogError(Exception):
    """The log cannot be read."""


def last_block(lines: list[str]) -> tuple[list[str], re.Match[str] | None]:
    """The lines from after the last-but-one summary line to the last one."""
    ends = [i for i, line in enumerate(lines) if SUMMARY.match(line)]
    if not ends:
        return lines, None
    start = ends[-2] + 1 if len(ends) > 1 else 0
    return lines[start : ends[-1]], SUMMARY.match(lines[ends[-1]])


def parse_log(text: str) -> dict[str, Any]:
    """The sets, their windows and each pass's verdict, and the summary counts."""
    lines = [line.strip() for line in text.splitlines()]
    block, summary = last_block(lines)
    sets: dict[str, dict[str, Any]] = {}
    swaps: list[dict[str, Any]] = []
    cycles = None
    for line in block:
        if m := PASS_LINE.match(line):
            entry = sets.setdefault(m[1], {"set": m[1], "windows": int(m[3]), "passes": {}})
            entry["passes"][m[2]] = m[4]
        elif m := SWAP_EACH.match(line):
            sets.setdefault(m[1], {"set": m[1], "windows": None, "passes": {}})
            sets[m[1]]["swap_each_way"] = {"windows": int(m[2]), "result": m[3]}
        elif m := SWAP_SETS.match(line):
            swaps.append({"from": m[2], "to": m[3], "result": m[4]})
        elif m := CYCLES.match(line):
            cycles = {"cycles_compute": int(m[1]), "cycles_total": int(m[2])}
    for entry in sets.values():
        verdicts = list(entry["passes"].values())
        if "swap_each_way" in entry:
            verdicts.append(entry["swap_each_way"]["result"])
        entry["exact"] = bool(verdicts) and all(v == "exact" for v in verdicts)
    return {
        "sets": list(sets.values()),
        "set_swaps": swaps,
        "windows": sum(s["windows"] or 0 for s in sets.values()),
        "checks": None if summary is None else int(summary[1]),
        "mismatches": None if summary is None else int(summary[2]),
        "verdict": None if summary is None else summary[3],
        "cycles": cycles,
    }


def record(step: str, log: Path, exit_status: int | None, prov: dict[str, Any]) -> dict[str, Any]:
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise SimLogError(f"cannot read {log}: {exc}") from exc
    parsed = parse_log(text)
    passed = (
        parsed["verdict"] == "PASS"
        and parsed["mismatches"] == 0
        and exit_status in (0, None)
        and all(s["exact"] for s in parsed["sets"])
    )
    return {
        **prov,
        "task": "SPEC.md Task 10.5: the bit-exactness chain",
        "step": step,
        "label": LABELS[step],
        "log": str(log),
        "exit_status": exit_status,
        "passed": passed,
        **parsed,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--step", required=True, choices=sorted(LABELS))
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--exit", type=int, default=None, dest="exit_status")
    ap.add_argument("--results", type=Path, default=None, help="default: <results>/hw/<step>.json")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    out = args.results or Path(cfg.paths.results) / "hw" / f"{args.step}.json"
    try:
        found = record(args.step, args.log, args.exit_status, provenance(cfg))
    except SimLogError as exc:
        print(f"record_sim: {exc}", file=sys.stderr)
        return 2
    write_results(out, found)
    if found["checks"] is None:
        print(f"record_sim: no summary line in {args.log}; saved {out} as failed", file=sys.stderr)
        return 1
    print(
        f"record_sim: {args.step}: {len(found['sets'])} set(s), {found['windows']} windows, "
        f"{found['checks']} checks, {found['mismatches']} mismatches; saved {out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
