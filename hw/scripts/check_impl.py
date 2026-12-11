"""Check the implemented design against the Phase 8 gate (SPEC.md, Tasks 8.3 and 8.4).

Reads what ``make bitstream`` leaves in ``hw/build/out/`` and fails (decisions D83):

- on ``reports/timing_summary.rpt`` if the worst setup, hold or pulse-width slack is below
  zero, if no endpoint is timed, if ``check_timing`` finds any endpoint no constraint
  covers (register pins with no clock, unconstrained internal endpoints, inputs with no
  input delay, outputs with no output delay), or if FCLK_CLK0 (``clk_fpga_0``) is not at
  ``hw.clock_mhz``;
- on ``reports/utilization.rpt`` if LUTs exceed 60%, block RAM 60% or DSPs 50%;
- on ``seizure_accel.hwh`` unless ``seizure_accel_0`` and ``axi_dma_0`` each have one
  register range on M_AXI_GP0, inside its window and apart, and unless the hand-off's
  register map of ``seizure_accel_0`` gives each H1 argument the header's offset;
- on ``xseizure_accel_hw.h``, the driver header of the exported IP (``hw/build/ip/
  drivers/*/src/``, else under ``hw/build/hls/``), unless it gives every H1 argument an
  offset and H1's width. Task 8.4 says "the H2 table"; the register table is H1's.

``reports/power.rpt`` gives Vivado's vectorless power estimate, reported but not gated.
The script writes ``reports/phase8_impl.md``, pass or fail, with the checks, utilisation,
slack, an Fmax estimate and the power estimate, and the same figures as JSON in
``<results>/hw/impl.json`` (R12), from which Phase 10's report and energy figures read
them (SPEC.md, Tasks 10.3 and 10.5). When the gate passes, it also writes the build's
register map into ``docs/architecture.md``. The limits are the spec's acceptance
gate, not tunables, so they live here (as in D74). Exit status: 0 the gate passes, 1 it
fails, 2 a file is missing or lacks a figure the gate needs.

Usage::

    uv run python hw/scripts/check_impl.py [--config configs/default.yaml] \\
        [--out-dir hw/build/out] [--header PATH] [--report reports/phase8_impl.md] \\
        [--architecture docs/architecture.md] [--results <results>/hw/impl.json]
"""

from __future__ import annotations

import argparse
import math
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from seizure.config import config_hash, load_config
from seizure.eval.report import write_results

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUILD_DIR = REPO_ROOT / "hw" / "build"
DEFAULT_OUT_DIR = DEFAULT_BUILD_DIR / "out"
DEFAULT_REPORT = REPO_ROOT / "reports" / "phase8_impl.md"
DEFAULT_ARCHITECTURE = REPO_ROOT / "docs" / "architecture.md"
REGISTER_MAP = "## Register map"

#: Task 8.3's utilisation limits, in percent of the device, by the report's site type.
MAX_UTIL_PCT = {"Slice LUTs": 60.0, "Block RAM Tile": 60.0, "DSPs": 50.0}
#: The report's names for the site types it shows.
RESOURCES = {
    "Slice LUTs": "LUT",
    "Slice Registers": "FF",
    "Block RAM Tile": "BRAM (36 Kb tiles)",
    "DSPs": "DSP",
}
#: check_timing's counts of endpoints that no constraint covers.
UNCONSTRAINED = (
    "no_clock",
    "unconstrained_internal_endpoints",
    "no_input_delay",
    "no_output_delay",
)
#: FCLK_CLK0, as the Zynq PS's constraints name it.
FCLK = "clk_fpga_0"
#: The Zynq PS's parameter for the frequency its dividers give FCLK_CLK0.
ACT_FCLK = "PCW_ACT_FPGA0_PERIPHERAL_FREQMHZ"
#: The address window of M_AXI_GP0 on the Zynq-7000.
GP0_WINDOW = (0x4000_0000, 0x7FFF_FFFF)
#: The cells that the PYNQ driver finds by name (Task 8.1).
CELLS = ("axi_dma_0", "seizure_accel_0")
#: H1's control arguments: direction and width. Vitis HLS assigns the offsets.
H1_ARGS: dict[str, tuple[str, int]] = {
    "mode": ("in", 3),
    "flags": ("in", 8),
    "n_channels": ("in", 4),
    "alert_thresh": ("in", 32),
    "status": ("out", 32),
    "score": ("out", 32),
    "cycles_compute": ("out", 32),
    "cycles_total": ("out", 32),
    "profile_id": ("out", 32),
    "hw_version": ("out", 32),
}
HEADER = "xseizure_accel_hw.h"
#: Vitis HLS names the defines X<TOP>_<BUNDLE>_ADDR_<ARG>_DATA and ..._BITS_<ARG>_DATA.
DEFINE_PREFIX = "XSEIZURE_ACCEL_CONTROL_"
#: The timing summary's columns that the gate reads.
SUMMARY = {
    "wns": "WNS(ns)",
    "tns_total": "TNS Total Endpoints",
    "whs": "WHS(ns)",
    "wpws": "WPWS(ns)",
}


class ImplError(ValueError):
    """A file is missing or unreadable, or lacks a figure the gate needs."""


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    value: str
    limit: str


@dataclass(frozen=True)
class Resource:
    used: float
    available: float

    @property
    def pct(self) -> float:
        return 100.0 * self.used / self.available


@dataclass(frozen=True)
class Timing:
    summary: dict[str, float]
    clocks: dict[str, float]  # period in ns, by clock name
    check_timing: dict[str, int]


@dataclass(frozen=True)
class Handoff:
    ranges: dict[str, list[tuple[int, int, str]]]  # by instance: base, high, master
    registers: dict[str, int]  # seizure_accel_0's register offsets, by lower-case name
    ps_params: dict[str, str]


@dataclass
class Result:
    checks: list[Check] = field(default_factory=list)
    utilization: dict[str, Resource] = field(default_factory=dict)
    timing: Timing | None = None
    power: dict[str, str] = field(default_factory=dict)
    handoff: Handoff | None = None
    header: dict[str, tuple[int, int | None]] = field(default_factory=dict)
    header_path: Path | None = None
    build_info: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)

    @property
    def fmax_mhz(self) -> float | None:
        """1 / (period - WNS) on FCLK_CLK0: an estimate from this build's worst path."""
        if self.timing is None or FCLK not in self.timing.clocks:
            return None
        wns = self.timing.summary["wns"]
        span = self.timing.clocks[FCLK] - wns
        return 1000.0 / span if math.isfinite(wns) and span > 0 else None


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise ImplError(f"cannot read {path}: {exc}") from exc


def _int(text: str) -> int:
    text = text.strip()
    try:
        return int(text, 16) if text.lower().startswith("0x") else int(text, 10)
    except ValueError:
        raise ImplError(f"{text!r} is not a number") from None


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def parse_utilization(text: str) -> dict[str, Resource]:
    """Used and available counts by site type, from ``report_utilization``'s tables. A
    name's first row wins, so ``Slice LUTs`` is the total, not a sub-row."""
    found: dict[str, Resource] = {}
    columns: dict[str, int] | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            if not stripped.startswith("+"):
                columns = None  # the table has ended
            continue
        cells = _cells(stripped)
        if cells[0] == "Site Type":
            columns = {name: i for i, name in enumerate(cells)}
            continue
        if columns is None or "Used" not in columns or "Available" not in columns:
            continue
        try:
            used = float(cells[columns["Used"]])
            available = float(cells[columns["Available"]])
        except (ValueError, IndexError):
            continue
        name = cells[0].rstrip("*").strip()
        if name and available > 0:
            found.setdefault(name, Resource(used, available))
    return found


def _banner(lines: list[str], title: str) -> int:
    """The index just after the banner of a ``report_timing_summary`` section: a ``| <title>``
    line, then a ``| ----`` underline."""
    for i, line in enumerate(lines):
        if line.strip() == f"| {title}":
            underlined = i + 1 < len(lines) and lines[i + 1].strip().startswith("| -")
            return i + 2 if underlined else i + 1
    raise ImplError(f"the timing report has no '{title}' section")


def parse_timing(text: str) -> Timing:
    lines = text.splitlines()
    start = _banner(lines, "Design Timing Summary")
    at = next((i for i in range(start, len(lines)) if "WNS(ns)" in lines[i]), None)
    if at is None or at + 2 >= len(lines):
        raise ImplError("the Design Timing Summary has no WNS(ns) table")
    names = re.split(r"\s{2,}", lines[at].strip())
    values = lines[at + 2].split()
    if len(values) != len(names):
        raise ImplError(f"the Design Timing Summary has {len(names)} columns but values {values}")
    row = dict(zip(names, values, strict=True))
    summary: dict[str, float] = {}
    for key, column in SUMMARY.items():
        if column not in row:
            raise ImplError(f"the Design Timing Summary has no {column} column")
        try:
            summary[key] = float(row[column])
        except ValueError:
            raise ImplError(f"{column} is {row[column]!r}") from None

    clocks: dict[str, float] = {}
    for line in lines[_banner(lines, "Clock Summary") :]:
        if line.startswith("| "):
            break  # the next section
        m = re.match(r"^\s*(\S+)\s+\{[^}]*\}\s+([\d.]+)\s+[\d.]+\s*$", line)
        if m:
            clocks[m.group(1)] = float(m.group(2))

    check_timing: dict[str, int] = {}
    for line in lines:
        m = re.match(r"^\s*\d+\.\s+checking\s+(\w+)\s+\((\d+)\)\s*$", line)
        if m:
            check_timing.setdefault(m.group(1), int(m.group(2)))
    missing = [name for name in UNCONSTRAINED if name not in check_timing]
    if missing:
        raise ImplError(f"the timing report's check_timing has no {', '.join(missing)}")
    return Timing(summary, clocks, check_timing)


def parse_power(text: str) -> dict[str, str]:
    """The first value of every table row: the summary's and the on-chip components'."""
    found: dict[str, str] = {}
    for line in text.splitlines():
        if line.strip().startswith("|"):
            cells = _cells(line)
            if len(cells) >= 2 and cells[0]:
                found.setdefault(cells[0], cells[1])
    if "Total On-Chip Power (W)" not in found:
        raise ImplError("the power report has no Total On-Chip Power (W)")
    return found


def pl_dynamic_w(power: dict[str, str]) -> float | None:
    """The programmable logic's dynamic power: the report's dynamic power less the PS7's.
    Phase 10 reports it as Vivado's estimate (SPEC.md, Task 10.3)."""
    try:
        return float(power["Dynamic (W)"]) - float(power["PS7"])
    except (KeyError, ValueError):
        return None


def parse_hwh(path: Path) -> Handoff:
    """The register ranges that the Zynq PS sees, seizure_accel_0's register map and the
    PS's parameters, from the hardware hand-off."""
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError) as exc:
        raise ImplError(f"cannot read {path}: {exc}") from exc
    modules = list(root.iter("MODULE"))
    ps = next((m for m in modules if m.get("MODTYPE") == "processing_system7"), None)
    if ps is None:
        raise ImplError(f"{path.name} has no processing_system7 module")
    ranges: dict[str, list[tuple[int, int, str]]] = {}
    for memrange in ps.iter("MEMRANGE"):
        instance = memrange.get("INSTANCE", "")
        base, high = memrange.get("BASEVALUE"), memrange.get("HIGHVALUE")
        if base is None or high is None:
            continue
        master = memrange.get("MASTERBUSINTERFACE", "")
        ranges.setdefault(instance, []).append((_int(base), _int(high), master))
    registers: dict[str, int] = {}
    for module in modules:
        if module.get("INSTANCE") != "seizure_accel_0":
            continue
        for register in module.iter("REGISTER"):
            offset = next(
                (
                    p.get("VALUE")
                    for p in register.iter("PROPERTY")
                    if p.get("NAME") == "ADDRESS_OFFSET"
                ),
                None,
            )
            name = register.get("NAME")
            if name and offset is not None:
                registers.setdefault(name.lower(), _int(offset))
    params = {p.get("NAME", ""): p.get("VALUE", "") for p in ps.iter("PARAMETER")}
    return Handoff(ranges, registers, params)


def parse_header(text: str) -> dict[str, tuple[int, int | None]]:
    """Each argument's offset and width, from the driver header's ADDR and BITS defines."""
    number = r"(0x[0-9a-fA-F]+|\d+)"
    offsets = {
        m.group(1).lower(): _int(m.group(2))
        for m in re.finditer(
            rf"^#define\s+{DEFINE_PREFIX}ADDR_(\w+?)_DATA\s+{number}\s*$", text, re.M
        )
    }
    bits = {
        m.group(1).lower(): _int(m.group(2))
        for m in re.finditer(
            rf"^#define\s+{DEFINE_PREFIX}BITS_(\w+?)_DATA\s+{number}\s*$", text, re.M
        )
    }
    return {name: (offset, bits.get(name)) for name, offset in offsets.items()}


def find_header(build_dir: Path) -> Path:
    """The exported IP's driver header, else the one in the HLS project."""
    for pattern in (f"ip/drivers/*/src/{HEADER}", f"hls/**/{HEADER}"):
        found = sorted(build_dir.glob(pattern))
        if found:
            return found[0]
    raise ImplError(f"no {HEADER} under {build_dir / 'ip'} or {build_dir / 'hls'}: run make ip")


def parse_build_info(path: Path) -> dict[str, str]:
    """``key: value`` lines that the Vivado scripts write; empty if the file is missing."""
    if not path.is_file():
        return {}
    pairs = (line.split(":", 1) for line in _read(path).splitlines() if ":" in line)
    return {key.strip(): value.strip() for key, value in pairs}


def _hex(value: int) -> str:
    return f"0x{value:08X}"


def _timing_checks(timing: Timing, clock_mhz: float) -> list[Check]:
    s = timing.summary
    checks = [
        Check("worst negative slack (setup)", s["wns"] >= 0, f"{s['wns']:.3f} ns", ">= 0 ns"),
        Check("worst hold slack", s["whs"] >= 0, f"{s['whs']:.3f} ns", ">= 0 ns"),
        Check("worst pulse-width slack", s["wpws"] >= 0, f"{s['wpws']:.3f} ns", ">= 0 ns"),
        Check("timed endpoints", s["tns_total"] > 0, f"{s['tns_total']:,.0f}", "> 0"),
    ]
    for name in UNCONSTRAINED:
        count = timing.check_timing[name]
        checks.append(Check(f"check_timing {name}", count == 0, str(count), "0"))
    want = 1000.0 / clock_mhz
    period = timing.clocks.get(FCLK)
    checks.append(
        Check(
            f"{FCLK} period (hw.clock_mhz = {clock_mhz:g})",
            period is not None and abs(period - want) < 1e-3,
            "missing" if period is None else f"{period:.3f} ns",
            f"{want:.3f} ns",
        )
    )
    return checks


def _utilization_checks(util: dict[str, Resource]) -> list[Check]:
    checks = []
    for name, limit in MAX_UTIL_PCT.items():
        if name not in util:
            raise ImplError(f"the utilisation report has no '{name}' row")
        r = util[name]
        checks.append(
            Check(
                f"{RESOURCES[name]} utilisation",
                r.pct <= limit,
                f"{r.pct:.2f}% ({r.used:g} of {r.available:g})",
                f"<= {limit:g}%",
            )
        )
    return checks


def _address_checks(handoff: Handoff) -> list[Check]:
    checks = []
    spans = []
    for cell in CELLS:
        found = handoff.ranges.get(cell, [])
        ok = (
            len(found) == 1
            and found[0][2] == "M_AXI_GP0"
            and GP0_WINDOW[0] <= found[0][0] <= found[0][1] <= GP0_WINDOW[1]
        )
        value = ", ".join(f"{_hex(b)}-{_hex(h)} on {m or '?'}" for b, h, m in found) or "none"
        checks.append(
            Check(
                f"{cell} base address",
                ok,
                value,
                f"one range on M_AXI_GP0 in {_hex(GP0_WINDOW[0])}-{_hex(GP0_WINDOW[1])}",
            )
        )
        spans += found
    if len(spans) == len(CELLS):
        (b0, h0, _), (b1, h1, _) = sorted(spans)
        checks.append(
            Check("the two ranges are apart", h0 < b1, f"{_hex(h0)} < {_hex(b1)}", "no overlap")
        )
    return checks


def _register_checks(header: dict[str, tuple[int, int | None]], handoff: Handoff) -> list[Check]:
    in_header = []
    in_hwh = []
    for arg, (_, width) in H1_ARGS.items():
        if arg not in header:
            in_header.append(f"{arg} missing")
        elif header[arg][1] != width:
            in_header.append(f"{arg} is {header[arg][1]} bits")
        if arg not in handoff.registers:
            in_hwh.append(f"{arg} missing")
        elif arg in header and handoff.registers[arg] != header[arg][0]:
            in_hwh.append(f"{arg} at 0x{handoff.registers[arg]:X}, header 0x{header[arg][0]:X}")
    n = len(H1_ARGS)
    return [
        Check(
            f"H1's arguments in {HEADER}",
            not in_header,
            "; ".join(in_header) or f"all {n}, at H1's widths",
            "every H1 argument, at H1's width",
        ),
        Check(
            "seizure_accel_0's registers in the .hwh",
            not in_hwh,
            "; ".join(in_hwh) or f"all {n}, at the header's offsets",
            "every H1 argument, at the header's offset",
        ),
    ]


def _actual_fclk_mhz(build_info: dict[str, str], handoff: Handoff) -> float | None:
    """FCLK_CLK0 as the PS's dividers make it: build_info.txt's figure, else the .hwh's."""
    for text in (build_info.get("fclk0_actual_mhz"), handoff.ps_params.get(ACT_FCLK)):
        try:
            return float(text) if text is not None else None
        except ValueError:
            continue
    return None


def _clock_check(build_info: dict[str, str], handoff: Handoff, clock_mhz: float) -> Check:
    """The PS divides a PLL by two integers, so not every frequency is exact. Phases 9 and
    10 turn cycles into time at hw.clock_mhz, so the board must run at that clock."""
    actual = _actual_fclk_mhz(build_info, handoff)
    return Check(
        f"FCLK_CLK0 as the PS makes it (hw.clock_mhz = {clock_mhz:g})",
        actual is not None and abs(actual - clock_mhz) < 1e-3,
        "not recorded" if actual is None else f"{actual:.6f} MHz",
        f"{clock_mhz:g} MHz",
    )


def evaluate(out_dir: Path, header_path: Path, clock_mhz: float) -> Result:
    """Parse every input and run every check of the gate."""
    reports = out_dir / "reports"
    result = Result(header_path=header_path)
    result.timing = parse_timing(_read(reports / "timing_summary.rpt"))
    result.utilization = parse_utilization(_read(reports / "utilization.rpt"))
    result.power = parse_power(_read(reports / "power.rpt"))
    result.handoff = parse_hwh(out_dir / "seizure_accel.hwh")
    result.header = parse_header(_read(header_path))
    result.build_info = parse_build_info(reports / "build_info.txt")
    result.checks = (
        _timing_checks(result.timing, clock_mhz)
        + [_clock_check(result.build_info, result.handoff, clock_mhz)]
        + _utilization_checks(result.utilization)
        + _address_checks(result.handoff)
        + _register_checks(result.header, result.handoff)
    )
    return result


def _number(text: str) -> float | str:
    try:
        return float(text)
    except ValueError:
        return text


def results_record(
    result: Result, cfg_hash: str, commit: str, seed: int, clock_mhz: float
) -> dict[str, object]:
    """The gate's figures for ``<results>/hw/impl.json``: checks, utilisation, timing,
    the Fmax estimate and Vivado's power estimate, with the PL's dynamic share."""
    t = result.timing
    return {
        "task": "SPEC.md Tasks 8.3 and 8.4",
        "config_sha256": cfg_hash,
        "git_commit": commit,
        "seed": seed,
        "generated_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "passed": result.ok,
        "checks": [asdict(c) for c in result.checks],
        "utilization": {
            name: {"used": r.used, "available": r.available, "pct": r.pct}
            for name, r in result.utilization.items()
        },
        "timing": None if t is None else {"summary": t.summary, "clock_period_ns": t.clocks},
        "fmax_estimate_mhz": result.fmax_mhz,
        "clock_mhz": clock_mhz,
        "fclk0_actual_mhz": (
            None if result.handoff is None else _actual_fclk_mhz(result.build_info, result.handoff)
        ),
        "power": {
            "source": "Vivado report_power: a vectorless estimate, not a measurement",
            "values": {name: _number(v) for name, v in result.power.items()},
            "pl_dynamic_w": pl_dynamic_w(result.power),
        },
    }


def _git_commit() -> str:
    try:
        run = {"cwd": REPO_ROOT, "capture_output": True, "text": True, "check": True}
        head = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], **run).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], **run
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head + ("-dirty" if dirty else "")


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def render_report(result: Result, cfg_hash: str, commit: str, out_dir: Path) -> str:
    assert result.timing is not None and result.handoff is not None
    info = result.build_info
    failed = [c for c in result.checks if not c.ok]
    s = result.timing.summary
    lines = [
        "# Phase 8: implementation",
        "",
        "Research demonstrator, not a medical device. Generated by `hw/scripts/check_impl.py` "
        f"(`make bitstream`) from Vivado's reports in `{_rel(out_dir)}/reports/`; config "
        f"SHA-256 `{cfg_hash[:12]}`, git commit `{commit}`, generated "
        f"{datetime.now(UTC).replace(microsecond=0).isoformat()}.",
        "",
        f"Built with Vivado {info.get('vivado', '(not recorded)')} for "
        f"{info.get('part', '(not recorded)')}. Zynq PS settings: "
        f"{info.get('ps7_settings', '(not recorded)')}. FCLK_CLK0: "
        f"{info.get('fclk0_mhz', '(not recorded)')} MHz asked, "
        f"{info.get('fclk0_actual_mhz', '(not recorded)')} MHz as the PS's dividers give it. "
        "Implementation strategy: "
        f"{info.get('impl_strategy', '(not recorded)')}.",
        "",
        "**Gate: passed.**"
        if not failed
        else f"**Gate: failed** ({len(failed)} of {len(result.checks)} checks).",
        "",
        "## Gate checks",
        "",
        "| Check | Value | Limit | Result |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {c.name} | {c.value} | {c.limit} | {'pass' if c.ok else '**FAIL**'} |"
        for c in result.checks
    ]
    lines += [
        "",
        "## Utilisation",
        "",
        "| Resource | Used | Available | Utilisation | Limit |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, label in RESOURCES.items():
        r = result.utilization.get(name)
        if r is not None:
            limit = f"{MAX_UTIL_PCT[name]:g}%" if name in MAX_UTIL_PCT else "–"
            lines.append(f"| {label} | {r.used:,g} | {r.available:,g} | {r.pct:.2f}% | {limit} |")
    fmax = result.fmax_mhz
    period = result.timing.clocks.get(FCLK)
    lines += [
        "",
        "## Timing",
        "",
        "| Setup WNS | Hold WHS | Pulse-width WPWS | Timed endpoints |",
        "|---:|---:|---:|---:|",
        f"| {s['wns']:.3f} ns | {s['whs']:.3f} ns | {s['wpws']:.3f} ns | {s['tns_total']:,.0f} |",
        "",
        f"FCLK_CLK0 (`{FCLK}`): "
        + ("not in the report." if period is None else f"{period:.3f} ns.")
        + (
            ""
            if fmax is None
            else f" Fmax estimate: 1000 / ({period:.3f} - {s['wns']:.3f}) = {fmax:.1f} MHz. "
            "This is an estimate from this build's worst setup path; a build at a faster "
            "clock places and routes differently, so only such a build can confirm it."
        ),
        "",
        "## Power (estimate)",
        "",
        "Vivado's vectorless estimate from `report_power`, made without simulation activity: "
        "an estimate, not a measurement (Phase 10 measures the board).",
        "",
        "| Quantity | Estimate |",
        "|---|---:|",
    ]
    for key in (
        "Total On-Chip Power (W)",
        "Dynamic (W)",
        "PS7",
        "Device Static (W)",
        "Junction Temperature (C)",
        "Confidence Level",
    ):
        if key in result.power:
            label = "PS7 (W), part of the dynamic power" if key == "PS7" else key
            lines.append(f"| {label} | {result.power[key]} |")
            if key == "PS7" and (pl := pl_dynamic_w(result.power)) is not None:
                lines.append(f"| PL dynamic (W): dynamic less PS7, Phase 10's figure | {pl:.3f} |")
    lines += [
        "",
        "## Address map and registers",
        "",
        "| Cell | Base | High | Master |",
        "|---|---|---|---|",
    ]
    for cell in CELLS:
        for base, high, master in result.handoff.ranges.get(cell, []):
            lines.append(f"| `{cell}` | `{_hex(base)}` | `{_hex(high)}` | {master} |")
    header_name = _rel(result.header_path) if result.header_path else HEADER
    lines += [
        "",
        f"Offsets of H1's arguments in `{header_name}` and in the hand-off's register map. "
        "Vitis HLS assigns them; the driver reads them from `ip.register_map` or the header "
        "and never hard-codes them (H1).",
        "",
        "| Argument | Direction | H1 width | Header offset | Header width | .hwh offset |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for arg, (direction, width) in H1_ARGS.items():
        offset, bits = result.header.get(arg, (None, None))
        in_hwh = result.handoff.registers.get(arg)
        lines.append(
            f"| `{arg}` | {direction} | {width} | "
            f"{'–' if offset is None else f'`0x{offset:02X}`'} | "
            f"{'–' if bits is None else bits} | "
            f"{'–' if in_hwh is None else f'`0x{in_hwh:02X}`'} |"
        )
    return "\n".join(lines) + "\n"


def render_register_map(result: Result, cfg_hash: str, commit: str) -> str:
    """The register-map section of ``docs/architecture.md``, from the build that passed."""
    assert result.handoff is not None
    lines = [
        REGISTER_MAP,
        "",
        "Written by `hw/scripts/check_impl.py` when the Phase 8 gate passed, from the build's "
        f"`.hwh` and the IP's driver header (config SHA-256 `{cfg_hash[:12]}`, git commit "
        f"`{commit}`). Vitis HLS assigns the offsets; the driver reads them from "
        "`ip.register_map`, never from hard-coded values (H1).",
        "",
        "| Cell | Base | High |",
        "|---|---|---|",
    ]
    for cell in CELLS:
        for base, high, _ in result.handoff.ranges.get(cell, []):
            lines.append(f"| `{cell}` | `{_hex(base)}` | `{_hex(high)}` |")
    lines += [
        "",
        "Control registers of `seizure_accel_0` (bundle `control`):",
        "",
        "| Argument | Direction | Width | Offset |",
        "|---|---|---:|---:|",
    ]
    for arg, (direction, width) in H1_ARGS.items():
        lines.append(f"| `{arg}` | {direction} | {width} | `0x{result.header[arg][0]:02X}` |")
    return "\n".join(lines) + "\n"


def update_architecture(path: Path, section: str) -> None:
    """Replace the page's register-map section, up to the next section or the end."""
    text = _read(path)
    start = text.find(f"\n{REGISTER_MAP}\n")
    if start < 0:
        raise ImplError(f"{path} has no '{REGISTER_MAP}' section")
    start += 1
    end = text.find("\n## ", start + len(REGISTER_MAP))
    rest = "" if end < 0 else "\n" + text[end + 1 :]
    path.write_text(text[:start] + section + rest, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    ap.add_argument("--header", type=Path, default=None)
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--architecture", type=Path, default=DEFAULT_ARCHITECTURE)
    ap.add_argument("--results", type=Path, default=None, help="default: <results>/hw/impl.json")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    results = args.results or Path(cfg.paths.results) / "hw" / "impl.json"
    try:
        header = args.header if args.header is not None else find_header(args.build_dir)
        result = evaluate(args.out_dir, header, cfg.hw.clock_mhz)
    except ImplError as exc:
        print(f"check_impl: {exc}", file=sys.stderr)
        return 2
    for c in result.checks:
        print(f"  {'ok  ' if c.ok else 'FAIL'} {c.name:<44} {c.value}  (limit {c.limit})")
    cfg_hash, commit = config_hash(cfg), _git_commit()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render_report(result, cfg_hash, commit, args.out_dir), encoding="utf-8")
    write_results(results, results_record(result, cfg_hash, commit, cfg.seed, cfg.hw.clock_mhz))
    failed = sum(not c.ok for c in result.checks)
    if failed:
        print(f"check_impl: {failed} check(s) failed; wrote {args.report}")
        return 1
    try:
        update_architecture(args.architecture, render_register_map(result, cfg_hash, commit))
    except ImplError as exc:
        print(f"check_impl: the gate passed, but {exc}", file=sys.stderr)
        return 2
    print(
        f"check_impl: gate passed; wrote {args.report} and the register map in {args.architecture}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
