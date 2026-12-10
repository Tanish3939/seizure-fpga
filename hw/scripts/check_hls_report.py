"""Check Vitis HLS synthesis estimates against the Phase 7 budget (SPEC.md, Task 7.9).

Reads ``csynth.xml`` (the whole design) and the per-module ``*_csynth.xml`` files that
``csynth_design`` writes to ``<project>/solution1/syn/report/``, and fails unless:

- DSP <= 40, BRAM36 <= 40 (80 BRAM_18K), LUT <= 25,000, FF <= 30,000;
- the estimated clock period <= 8.75 ns (10 ns less the 12.5 % uncertainty);
- the worst-case latency of a call <= 100,000 cycles. This bounds INFER: the worst case
  over all modes is DEBUG_LAYERS, which is INFER plus the debug stream;
- every CNN loop (``CONV_MAC``, ``POOL_PASS``, ``GAP``, ``FC``) is pipelined with II = 1;
- the CNN's cycles (the conv_layer, max_pool and head modules, worst case) are within 10 %
  of N9 at ``hw.max_channels`` channels: 34,880 cycles for v1 at 8 channels (27,712 at 4).

The budget is the spec's acceptance gate, not a tunable, so it lives here rather than in
the config (decisions D74). Exit status: 0 within budget, 1 over it, 2 no usable report.

Usage::

    uv run python hw/scripts/check_hls_report.py [--config configs/default.yaml] \\
        [--report-dir hw/build/hls/solution1/syn/report]
"""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT_DIR = REPO_ROOT / "hw" / "build" / "hls" / "solution1" / "syn" / "report"

#: The Phase 7 budget for synthesis estimates.
MAX_DSP = 40
MAX_BRAM36 = 40
MAX_LUT = 25_000
MAX_FF = 30_000
MAX_CLOCK_NS = 8.75
MAX_CALL_LATENCY = 100_000
CNN_OVERHEAD = 0.10
#: Loop labels in hw/hls/src/cnn.cpp that must reach II = 1.
CNN_LOOPS = ("CONV_MAC", "POOL_PASS", "GAP", "FC")
#: Module name prefixes whose latencies make up the CNN's compute (not its debug stream).
CNN_MODULES = ("conv_layer", "max_pool", "head")
#: The FC layer's MACs, one per cycle in N9's count.
FC_CYCLES = 2 * 32


class ReportError(ValueError):
    """The report is missing, unreadable or lacks a figure the budget needs."""


@dataclass(frozen=True)
class Check:
    name: str
    value: float
    limit: float
    unit: str = ""

    @property
    def ok(self) -> bool:
        return self.value <= self.limit


def _number(root: ET.Element, path: str, where: Path) -> float:
    node = root.find(path)
    if node is None or node.text is None:
        raise ReportError(f"{where.name} has no {path}")
    text = node.text.strip()
    try:
        return float(text)
    except ValueError:
        raise ReportError(
            f"{where.name}: {path} is {text!r}; a loop without a trip count leaves it "
            "undefined (add LOOP_TRIPCOUNT)"
        ) from None


def _first_number(root: ET.Element, paths: tuple[str, ...], where: Path) -> float:
    for path in paths:
        if root.find(path) is not None:
            return _number(root, path, where)
    raise ReportError(f"{where.name} has none of {', '.join(paths)}")


def _parse(path: Path) -> ET.Element:
    try:
        return ET.parse(path).getroot()
    except (OSError, ET.ParseError) as exc:
        raise ReportError(f"cannot read {path}: {exc}") from exc


def _loops(element: ET.Element) -> Iterator[ET.Element]:
    """Every loop under SummaryOfLoopLatency: elements holding a PipelineII or TripCount."""
    for child in element:
        if child.find("PipelineII") is not None or child.find("TripCount") is not None:
            yield child
        yield from _loops(child)


def n9_cycles(p: dict[str, int]) -> int:
    """N9's cycles at PAR MACs per clock for MAX_CH input channels, FC included."""
    cycles = FC_CYCLES
    for i in (1, 2, 3):
        cycles += p[f"L{i}_LOUT"] * (p[f"L{i}_COUT"] // p["PAR"]) * p[f"L{i}_CIN"] * p[f"L{i}_K"]
    return cycles


def checks(report_dir: Path, p: dict[str, int]) -> tuple[list[Check], list[str]]:
    """The budget checks, and the loop problems (a loop not at II = 1, or not pipelined)."""
    top_path = report_dir / "csynth.xml"
    if not top_path.is_file():
        raise ReportError(f"no {top_path}: run csynth_design first (make hls-cosim)")
    top = _parse(top_path)
    res = "AreaEstimates/Resources/"
    out = [
        Check("DSP", _first_number(top, (res + "DSP", res + "DSP48E"), top_path), MAX_DSP),
        Check("BRAM36", _number(top, res + "BRAM_18K", top_path) / 2, MAX_BRAM36),
        Check("LUT", _number(top, res + "LUT", top_path), MAX_LUT),
        Check("FF", _number(top, res + "FF", top_path), MAX_FF),
        Check(
            "estimated clock",
            _number(
                top, "PerformanceEstimates/SummaryOfTimingAnalysis/EstimatedClockPeriod", top_path
            ),
            MAX_CLOCK_NS,
            " ns",
        ),
        Check(
            "worst-case latency of a call",
            _number(
                top, "PerformanceEstimates/SummaryOfOverallLatency/Worst-caseLatency", top_path
            ),
            MAX_CALL_LATENCY,
            " cycles",
        ),
    ]

    loop_problems: list[str] = []
    seen: dict[str, int] = {label: 0 for label in CNN_LOOPS}
    cnn_cycles = 0.0
    cnn_modules = 0
    for path in sorted(report_dir.glob("*_csynth.xml")):
        root = _parse(path)
        module = path.name.removesuffix("_csynth.xml")
        summary = root.find("PerformanceEstimates/SummaryOfLoopLatency")
        for loop in _loops(summary) if summary is not None else ():
            label = next(
                (x for x in CNN_LOOPS if loop.tag == x or loop.tag.endswith("_" + x)), None
            )
            if label is None:
                continue
            seen[label] += 1
            ii = loop.findtext("PipelineII", default="").strip()
            if ii != "1":
                loop_problems.append(f"{module}: loop {loop.tag} has II {ii or 'none'}, not 1")
        if module.startswith(CNN_MODULES) and "_Pipeline_" not in module:
            path_latency = "PerformanceEstimates/SummaryOfOverallLatency/Worst-caseLatency"
            cnn_cycles += _number(root, path_latency, path)
            cnn_modules += 1
    loop_problems += [f"no loop {label} in any module report" for label, n in seen.items() if not n]
    if cnn_modules == 0:
        raise ReportError(f"{report_dir} has no conv_layer, max_pool or head module report")
    target = n9_cycles(p)
    out.append(
        Check(f"CNN cycles (N9: {target:,})", cnn_cycles, target * (1 + CNN_OVERHEAD), " cycles")
    )
    return out, loop_problems


def _load_params(config: str, sets: list[str]) -> dict[str, int]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from gen_params import params  # a sibling script, not a package

    from seizure.config import load_config

    return params(load_config(config, sets))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    args = ap.parse_args(argv)
    try:
        results, loop_problems = checks(args.report_dir, _load_params(args.config, args.set))
    except ReportError as exc:
        print(f"check_hls_report: {exc}", file=sys.stderr)
        return 2
    for c in results:
        verdict = "ok  " if c.ok else "OVER"
        print(f"  {verdict} {c.name:<34} {c.value:>12,.2f} <= {c.limit:,.2f}{c.unit}")
    for problem in loop_problems:
        print(f"  LOOP {problem}")
    failed = [c.name for c in results if not c.ok] + loop_problems
    print("check_hls_report: " + ("within budget" if not failed else f"{len(failed)} problem(s)"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
