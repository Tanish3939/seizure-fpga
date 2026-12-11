"""The Phase 8 gate (SPEC.md, Tasks 8.3 and 8.4) on synthetic Vivado reports.

The reports follow the layout Vivado 2023.1 writes: ``report_utilization``,
``report_timing_summary`` and ``report_power`` text, the block design's ``.hwh`` hand-off
and Vitis HLS's driver header. The real ones come only from a Vivado machine (decisions
D81, D83), so this pins the parser's reading of them, as D78 did for Phase 7.
"""

# The fixtures keep the width of Vivado's tables, which run past 100 columns.
# ruff: noqa: E501

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

#: Offsets as Vitis HLS lays out an s_axilite bundle: control registers first, then each
#: argument in order, an output followed by its ap_vld register.
OFFSETS = {
    "mode": 0x10,
    "flags": 0x18,
    "n_channels": 0x20,
    "alert_thresh": 0x28,
    "status": 0x30,
    "score": 0x40,
    "cycles_compute": 0x50,
    "cycles_total": 0x60,
    "profile_id": 0x70,
    "hw_version": 0x80,
}
WIDTHS = {"mode": 3, "flags": 8, "n_channels": 4}  # the rest are 32 bits
OUTPUTS = {"status", "score", "cycles_compute", "cycles_total", "profile_id", "hw_version"}

UTILIZATION = """\
Copyright 1986-2022 Xilinx, Inc. All Rights Reserved. Copyright 2022-2023 Advanced Micro Devices, Inc. All Rights Reserved.
---------------------------------------------------------------------------------------------------------------------------------------------
| Tool Version : Vivado v.2023.1 (lin64) Build 3865809 Sun May  7 15:04:56 MDT 2023
| Date         : Thu Dec 10 12:00:00 2026
| Host         : vivado-gate running 64-bit Ubuntu 22.04.5 LTS
| Command      : report_utilization -file /home/u/seizure-fpga/hw/build/out/reports/utilization.rpt
| Design       : seizure_bd_wrapper
| Device       : xc7z020clg400-1
| Speed File   : -1
| Design State : Routed
---------------------------------------------------------------------------------------------------------------------------------------------

Utilization Design Information

Table of Contents
-----------------
1. Slice Logic
1.1 Summary of Registers by Type
2. Slice Logic Distribution
3. Memory
4. DSP

1. Slice Logic
--------------

+----------------------------+-------+-------+------------+-----------+-------+
|          Site Type         |  Used | Fixed | Prohibited | Available | Util% |
+----------------------------+-------+-------+------------+-----------+-------+
| Slice LUTs{star}                 | {luts} |     0 |          0 |     53200 | 22.57 |
|   LUT as Logic             | 11204 |     0 |          0 |     53200 | 21.06 |
|   LUT as Memory            |   802 |     0 |          0 |     17400 |  4.61 |
|     LUT as Distributed RAM |   544 |     0 |            |           |       |
|     LUT as Shift Register  |   258 |     0 |            |           |       |
| Slice Registers            | 14710 |     0 |          0 |    106400 | 13.83 |
|   Register as Flip Flop    | 14710 |     0 |          0 |    106400 | 13.83 |
|   Register as Latch        |     0 |     0 |          0 |    106400 |  0.00 |
| F7 Muxes                   |   318 |     0 |          0 |     26600 |  1.20 |
| F8 Muxes                   |    64 |     0 |          0 |     13300 |  0.48 |
+----------------------------+-------+-------+------------+-----------+-------+


1.1 Summary of Registers by Type
--------------------------------

+-------+--------------+-------------+--------------+
| Total | Clock Enable | Synchronous | Asynchronous |
+-------+--------------+-------------+--------------+
| 0     |            _ |           - |            - |
| 14710 |          Yes |           - |          Set |
+-------+--------------+-------------+--------------+


2. Slice Logic Distribution
---------------------------

+--------------------------------------------+-------+-------+------------+-----------+-------+
|                  Site Type                 |  Used | Fixed | Prohibited | Available | Util% |
+--------------------------------------------+-------+-------+------------+-----------+-------+
| Slice                                      |  5120 |     0 |          0 |     13300 | 38.50 |
|   SLICEL                                   |  3400 |     0 |            |           |       |
|   LUT as Logic                             | 11204 |     0 |          0 |     53200 | 21.06 |
| Unique Control Sets                        |   410 |       |          0 |     13300 |  3.08 |
+--------------------------------------------+-------+-------+------------+-----------+-------+


3. Memory
---------

+-------------------+------+-------+------------+-----------+-------+
|     Site Type     | Used | Fixed | Prohibited | Available | Util% |
+-------------------+------+-------+------------+-----------+-------+
| Block RAM Tile    | {bram} |     0 |          0 |       140 | 23.93 |
|   RAMB36/FIFO*    |   30 |     0 |          0 |       140 | 21.43 |
|     RAMB36E1 only |   30 |       |            |           |       |
|   RAMB18          |    7 |     0 |          0 |       280 |  2.50 |
|     RAMB18E1 only |    7 |       |            |           |       |
+-------------------+------+-------+------------+-----------+-------+
* Note: Each Block RAM Tile only has one FIFO logic available and therefore can accommodate only one FIFO36E1 or one FIFO18E1.


4. DSP
------

+----------------+------+-------+------------+-----------+-------+
|    Site Type   | Used | Fixed | Prohibited | Available | Util% |
+----------------+------+-------+------------+-----------+-------+
| DSPs           |   {dsps} |     0 |          0 |       220 | 10.00 |
|   DSP48E1 only |   {dsps} |       |            |           |       |
+----------------+------+-------+------------+-----------+-------+
"""

CHECKS = (
    "no_clock",
    "constant_clock",
    "pulse_width_clock",
    "unconstrained_internal_endpoints",
    "no_input_delay",
    "no_output_delay",
    "multiple_clock",
    "generated_clocks",
    "loops",
    "partial_input_delay",
    "partial_output_delay",
    "latch_loops",
)

TIMING = """\
Copyright 1986-2022 Xilinx, Inc. All Rights Reserved. Copyright 2022-2023 Advanced Micro Devices, Inc. All Rights Reserved.
------------------------------------------------------------------------------------------------------------------------------------------------------------------
| Tool Version      : Vivado v.2023.1 (lin64) Build 3865809 Sun May  7 15:04:56 MDT 2023
| Command           : report_timing_summary -max_paths 10 -file /home/u/seizure-fpga/hw/build/out/reports/timing_summary.rpt
| Design            : seizure_bd_wrapper
| Device            : 7z020-clg400
| Speed File        : -1  PRODUCTION 1.12 2019-11-22
| Design State      : Routed
| Temperature Grade : C
------------------------------------------------------------------------------------------------------------------------------------------------------------------

Timing Summary Report

------------------------------------------------------------------------------------------------
| Timer Settings
| --------------
------------------------------------------------------------------------------------------------

  Enable Multi Corner Analysis               :  Yes
  Enable Pessimism Removal                   :  Yes


check_timing report

Table of Contents
-----------------
{toc}

{sections}

------------------------------------------------------------------------------------------------
| Design Timing Summary
| ---------------------
------------------------------------------------------------------------------------------------

    WNS(ns)      TNS(ns)  TNS Failing Endpoints  TNS Total Endpoints      WHS(ns)      THS(ns)  THS Failing Endpoints  THS Total Endpoints     WPWS(ns)     TPWS(ns)  TPWS Failing Endpoints  TPWS Total Endpoints
    -------      -------  ---------------------  -------------------      -------      -------  ---------------------  -------------------     --------     --------  ----------------------  --------------------
{wns:>11}  {tns:>11}  {tns_fail:>21}  {endpoints:>19}  {whs:>11}  {ths:>11}  {ths_fail:>21}  {endpoints:>19}  {wpws:>11}  {tpws:>11}  {tpws_fail:>22}  {pw_endpoints:>20}


{verdict}


------------------------------------------------------------------------------------------------
| Clock Summary
| -------------
------------------------------------------------------------------------------------------------

Clock       Waveform(ns)       Period(ns)      Frequency(MHz)
-----       ------------       ----------      --------------
clk_fpga_0  {{0.000 {half:.3f}}}      {period:.3f}          {freq:.3f}


------------------------------------------------------------------------------------------------
| Intra Clock Table
| -----------------
------------------------------------------------------------------------------------------------

Clock             WNS(ns)      TNS(ns)  TNS Failing Endpoints  TNS Total Endpoints      WHS(ns)      THS(ns)  THS Failing Endpoints  THS Total Endpoints     WPWS(ns)     TPWS(ns)  TPWS Failing Endpoints  TPWS Total Endpoints
-----             -------      -------  ---------------------  -------------------      -------      -------  ---------------------  -------------------     --------     --------  ----------------------  --------------------
clk_fpga_0      {wns:>11}  {tns:>11}  {tns_fail:>21}  {endpoints:>19}  {whs:>11}  {ths:>11}  {ths_fail:>21}  {endpoints:>19}  {wpws:>11}  {tpws:>11}  {tpws_fail:>22}  {pw_endpoints:>20}
"""

POWER = """\
Copyright 1986-2022 Xilinx, Inc. All Rights Reserved. Copyright 2022-2023 Advanced Micro Devices, Inc. All Rights Reserved.
----------------------------------------------------------------------------------------------------------------------------------------------------
| Tool Version     : Vivado v.2023.1 (lin64) Build 3865809 Sun May  7 15:04:56 MDT 2023
| Command          : report_power -file /home/u/seizure-fpga/hw/build/out/reports/power.rpt
| Design           : seizure_bd_wrapper
| Device           : xc7z020clg400-1
| Design State     : routed
----------------------------------------------------------------------------------------------------------------------------------------------------

Power Report

1. Summary
----------

+--------------------------+--------------+
| Total On-Chip Power (W)  | 1.712        |
| Design Power Budget (W)  | Unspecified* |
| Power Budget Margin (W)  | NA           |
| Dynamic (W)              | 1.564        |
| Device Static (W)        | 0.148        |
| Effective TJA (C/W)      | 11.5         |
| Max Ambient (C)          | 65.3         |
| Junction Temperature (C) | 44.7         |
| Confidence Level         | Low          |
| Setting File             | ---          |
| Simulation Activity File | ---          |
| Design Nets Matched      | NA           |
+--------------------------+--------------+
* Specify Design Power Budget using, set_operating_conditions -design_power_budget <value in Watts>


1.1 On-Chip Components
----------------------

+--------------------------+-----------+----------+-----------+-----------------+
| On-Chip                  | Power (W) | Used     | Available | Utilization (%) |
+--------------------------+-----------+----------+-----------+-----------------+
| Clocks                   |     0.031 |        3 |       --- |             --- |
| Slice Logic              |     0.012 |    29011 |       --- |             --- |
| Signals                  |     0.020 |    20123 |       --- |             --- |
| Block RAM                |     0.025 |     33.5 |       140 |           23.93 |
| DSPs                     |     0.010 |       22 |       220 |           10.00 |
| PS7                      |     1.466 |        1 |       --- |             --- |
| Static Power             |     0.148 |          |           |                 |
| Total                    |     1.712 |          |           |                 |
+--------------------------+-----------+----------+-----------+-----------------+
"""


def utilization_rpt(luts: int = 12006, bram: str = "33.5", dsps: int = 22, star: str = "") -> str:
    return UTILIZATION.format(luts=luts, bram=bram, dsps=dsps, star=star)


def timing_rpt(
    wns: float = 1.234,
    whs: float = 0.019,
    wpws: float = 3.75,
    endpoints: int = 38214,
    period: float = 10.0,
    counts: dict[str, int] | None = None,
) -> str:
    counts = {name: 0 for name in CHECKS} | (counts or {})
    toc = "\n".join(f"{i}. checking {name} ({counts[name]})" for i, name in enumerate(CHECKS, 1))
    sections = "\n\n".join(
        f"{i}. checking {name} ({counts[name]})\n{'-' * 30}\n There are {counts[name]} pins.\n"
        for i, name in enumerate(CHECKS, 1)
    )
    met = wns >= 0 and whs >= 0 and wpws >= 0
    return TIMING.format(
        toc=toc,
        sections=sections,
        wns=f"{wns:.3f}",
        tns=f"{min(wns, 0) * 3:.3f}",
        tns_fail=0 if wns >= 0 else 3,
        endpoints=endpoints,
        whs=f"{whs:.3f}",
        ths=f"{min(whs, 0):.3f}",
        ths_fail=0 if whs >= 0 else 1,
        wpws=f"{wpws:.3f}",
        tpws=f"{min(wpws, 0):.3f}",
        tpws_fail=0 if wpws >= 0 else 1,
        pw_endpoints=15876,
        verdict="All user specified timing constraints are met."
        if met
        else "Timing constraints are not met.",
        half=period / 2,
        period=period,
        freq=1000.0 / period,
    )


def _memrange(instance: str, base: int, high: int, master: str, slave: str) -> str:
    return (
        f'        <MEMRANGE ADDRESSBLOCK="Reg" BASENAME="C_BASEADDR" BASEVALUE="0x{base:08X}" '
        f'HIGHNAME="C_HIGHADDR" HIGHVALUE="0x{high:08X}" INSTANCE="{instance}" IS_DATA="TRUE" '
        f'IS_INSTRUCTION="TRUE" MASTERBUSINTERFACE="{master}" MEMTYPE="REGISTER" '
        f'SLAVEBUSINTERFACE="{slave}"/>'
    )


def _register(name: str, offset: str, width: int) -> str:
    return f"""\
            <REGISTER NAME="{name}">
              <PROPERTY NAME="DESCRIPTION" VALUE="Data signal of {name}"/>
              <PROPERTY NAME="ADDRESS_OFFSET" VALUE="{offset}"/>
              <PROPERTY NAME="SIZE" VALUE="32"/>
              <PROPERTY NAME="ACCESS" VALUE="read-write"/>
              <FIELDS>
                <FIELD NAME="{name}">
                  <PROPERTY NAME="BIT_OFFSET" VALUE="0"/>
                  <PROPERTY NAME="BIT_WIDTH" VALUE="{width}"/>
                </FIELD>
              </FIELDS>
            </REGISTER>"""


def hwh(
    ranges: dict[str, tuple[int, int, str]] | None = None,
    registers: dict[str, int] | None = None,
    hex_offsets: bool = False,
) -> str:
    """A hand-off as Vivado 2023.1 writes it, cut to the parts the gate reads (and some it
    must skip: the DMA's own registers and its memory map of the PS's DDR)."""
    ranges = (
        {
            "axi_dma_0": (0x4040_0000, 0x4040_FFFF, "M_AXI_GP0"),
            "seizure_accel_0": (0x4000_0000, 0x4000_FFFF, "M_AXI_GP0"),
        }
        if ranges is None
        else ranges
    )
    registers = dict(OFFSETS) if registers is None else registers
    slaves = {"axi_dma_0": "S_AXI_LITE", "seizure_accel_0": "s_axi_control"}
    memranges = "\n".join(_memrange(i, b, h, m, slaves[i]) for i, (b, h, m) in ranges.items())
    regs = [_register("CTRL", "0x0" if hex_offsets else "0", 32)]
    for name, offset in registers.items():
        value = f"0x{offset:X}" if hex_offsets else str(offset)
        regs.append(_register(name, value, WIDTHS.get(name, 32)))
        if name in OUTPUTS:
            regs.append(_register(f"{name}_ctrl", str(offset + 4), 1))
    regs_text = "\n".join(regs)
    return f"""\
<?xml version="1.0" encoding="UTF-8" standalone="no" ?>
<EDKSYSTEM EDWVERSION="1.2" TIMESTAMP="Thu Dec 10 12:00:00 2026" VIVADOVERSION="2023.1">

  <SYSTEMINFO ARCH="zynq" BOARD="tul.com.tw:pynq-z2:part0:1.0" DEVICE="7z020" NAME="seizure_bd" PACKAGE="clg400" SPEEDGRADE="-1"/>

  <MODULES>
    <MODULE COREREVISION="30" FULLNAME="/axi_dma_0" HWVERSION="7.1" INSTANCE="axi_dma_0" IPTYPE="PERIPHERAL" IS_ENABLE="1" MODCLASS="PERIPHERAL" MODTYPE="axi_dma" VLNV="xilinx.com:ip:axi_dma:7.1">
      <ADDRESSBLOCKS>
        <ADDRESSBLOCK ACCESS="read-write" INTERFACE="S_AXI_LITE" NAME="Reg" RANGE="65536" USAGE="register">
          <REGISTERS>
{_register("MM2S_DMACR", "0x0", 32)}
          </REGISTERS>
        </ADDRESSBLOCK>
      </ADDRESSBLOCKS>
      <MEMORYMAP>
        <MEMRANGE ADDRESSBLOCK="HP0_DDR_LOWOCM" BASENAME="C_BASEADDR" BASEVALUE="0x00000000" HIGHNAME="C_HIGHADDR" HIGHVALUE="0x1FFFFFFF" INSTANCE="processing_system7_0" IS_DATA="TRUE" IS_INSTRUCTION="FALSE" MASTERBUSINTERFACE="M_AXI_MM2S" MEMTYPE="MEMORY" SLAVEBUSINTERFACE="S_AXI_HP0"/>
      </MEMORYMAP>
    </MODULE>
    <MODULE COREREVISION="6" FULLNAME="/processing_system7_0" HWVERSION="5.5" INSTANCE="processing_system7_0" IPTYPE="PERIPHERAL" IS_ENABLE="1" MODCLASS="PROCESSOR" MODTYPE="processing_system7" VLNV="xilinx.com:ip:processing_system7:5.5">
      <PARAMETERS>
        <PARAMETER NAME="PCW_FPGA0_PERIPHERAL_FREQMHZ" VALUE="100"/>
        <PARAMETER NAME="PCW_ACT_FPGA0_PERIPHERAL_FREQMHZ" VALUE="100.000000"/>
      </PARAMETERS>
      <MEMORYMAP>
{memranges}
      </MEMORYMAP>
    </MODULE>
    <MODULE COREREVISION="2114" FULLNAME="/seizure_accel_0" HWVERSION="1.0" INSTANCE="seizure_accel_0" IPTYPE="PERIPHERAL" IS_ENABLE="1" MODCLASS="PERIPHERAL" MODTYPE="seizure_accel" VLNV="xilinx.com:hls:seizure_accel:1.0">
      <ADDRESSBLOCKS>
        <ADDRESSBLOCK ACCESS="read-write" INTERFACE="s_axi_control" NAME="Reg" RANGE="65536" USAGE="register">
          <REGISTERS>
{regs_text}
          </REGISTERS>
        </ADDRESSBLOCK>
      </ADDRESSBLOCKS>
    </MODULE>
  </MODULES>

</EDKSYSTEM>
"""


def header(offsets: dict[str, int] | None = None, widths: dict[str, int] | None = None) -> str:
    """The driver header as Vitis HLS 2023.1 writes it for the control bundle."""
    offsets = dict(OFFSETS) if offsets is None else offsets
    widths = {name: WIDTHS.get(name, 32) for name in OFFSETS} | (widths or {})
    prefix = "XSEIZURE_ACCEL_CONTROL_"
    lines = [
        "// ==============================================================",
        "// Vitis HLS - High-Level Synthesis from C, C++ and OpenCL v2023.1 (64-bit)",
        "// Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.",
        "// ==============================================================",
        "// control",
        "// 0x00 : Control signals",
        "//        bit 0  - ap_start (Read/Write/COH)",
        "// 0x10 : Data signal of mode",
        "//        bit 2~0 - mode[2:0] (Read/Write)",
        "",
        f"#define {prefix}ADDR_AP_CTRL             0x00",
        f"#define {prefix}ADDR_GIE                 0x04",
        f"#define {prefix}ADDR_IER                 0x08",
        f"#define {prefix}ADDR_ISR                 0x0c",
    ]
    for name, offset in offsets.items():
        lines.append(f"#define {prefix}ADDR_{name.upper()}_DATA {offset:#04x}")
        lines.append(f"#define {prefix}BITS_{name.upper()}_DATA {widths[name]}")
        if name in OUTPUTS:
            lines.append(f"#define {prefix}ADDR_{name.upper()}_CTRL {offset + 4:#04x}")
    return "\n".join(lines) + "\n"


BUILD_INFO = """\
vivado: 2023.1
part: xc7z020clg400-1
ps7_settings: board files tul.com.tw:pynq-z2:part0:1.0
fclk0_mhz: 100
fclk0_actual_mhz: 100.000000
impl_strategy: Vivado Implementation Defaults
jobs: 4
"""


@pytest.fixture(scope="module")
def chk(repo_root: Path):
    """``hw/scripts/check_impl.py``, imported as a module of its own."""
    path = repo_root / "hw" / "scripts" / "check_impl.py"
    spec = importlib.util.spec_from_file_location("hw_check_impl", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


def write_build(
    tmp_path: Path,
    *,
    utilization: str | None = None,
    timing: str | None = None,
    power: str | None = None,
    handoff: str | None = None,
    driver: str | None = None,
    build_info: str | None = None,
) -> Path:
    """A ``hw/build`` tree as ``make bitstream`` leaves it, with the IP's driver header."""
    build = tmp_path / "build"
    reports = build / "out" / "reports"
    reports.mkdir(parents=True)
    (reports / "utilization.rpt").write_text(
        utilization_rpt() if utilization is None else utilization
    )
    (reports / "timing_summary.rpt").write_text(timing_rpt() if timing is None else timing)
    (reports / "power.rpt").write_text(POWER if power is None else power)
    (reports / "build_info.txt").write_text(BUILD_INFO if build_info is None else build_info)
    (build / "out" / "seizure_accel.hwh").write_text(hwh() if handoff is None else handoff)
    src = build / "ip" / "drivers" / "seizure_accel_v1_0" / "src"
    src.mkdir(parents=True)
    (src / "xseizure_accel_hw.h").write_text(header() if driver is None else driver)
    return build


def run(chk, build: Path, tmp_path: Path, *extra: str) -> tuple[int, str]:
    """Run the gate on ``build``, with the report and a copy of the architecture page in
    ``tmp_path``, so that no test writes into the repository."""
    report = tmp_path / "phase8_impl.md"
    page = tmp_path / "architecture.md"
    if not page.exists():
        page.write_text((chk.REPO_ROOT / "docs" / "architecture.md").read_text())
    args = ["--build-dir", str(build), "--out-dir", str(build / "out"), "--report", str(report)]
    args += ["--results", str(tmp_path / "impl.json")]
    status = chk.main([*args, "--architecture", str(page), *extra])
    return status, report.read_text() if report.exists() else ""


def _failed(report: str) -> list[str]:
    return [line.split("|")[1].strip() for line in report.splitlines() if "**FAIL**" in line]


def test_a_good_build_passes(chk, tmp_path: Path) -> None:
    status, report = run(chk, write_build(tmp_path), tmp_path)
    assert status == 0
    assert "**Gate: passed.**" in report and not _failed(report)
    assert report.startswith("# Phase 8: implementation\n")
    assert "Research demonstrator, not a medical device." in report
    assert "Zynq PS settings: board files tul.com.tw:pynq-z2:part0:1.0." in report
    assert "FCLK_CLK0: 100 MHz asked, 100.000000 MHz as the PS's dividers give it." in report
    assert "| LUT | 12,006 | 53,200 | 22.57% | 60% |" in report
    assert "| BRAM (36 Kb tiles) | 33.5 | 140 | 23.93% | 60% |" in report
    assert "| DSP | 22 | 220 | 10.00% | 50% |" in report
    assert "| FF | 14,710 | 106,400 | 13.83% | – |" in report
    # 1000 / (10 - 1.234) MHz, labelled an estimate.
    assert "Fmax estimate: 1000 / (10.000 - 1.234) = 114.1 MHz." in report
    assert "an estimate, not a measurement" in report
    assert "| Total On-Chip Power (W) | 1.712 |" in report
    assert "| PS7 (W), part of the dynamic power | 1.466 |" in report
    assert "| PL dynamic (W): dynamic less PS7, Phase 10's figure | 0.098 |" in report
    assert "| `axi_dma_0` | `0x40400000` | `0x4040FFFF` | M_AXI_GP0 |" in report
    assert "| `n_channels` | in | 4 | `0x20` | 4 | `0x20` |" in report
    assert "| `hw_version` | out | 32 | `0x80` | 32 | `0x80` |" in report


def test_the_figures_are_saved_for_phase_10(chk, tmp_path: Path) -> None:
    status, _ = run(chk, write_build(tmp_path), tmp_path)
    record = json.loads((tmp_path / "impl.json").read_text())
    assert status == 0 and record["passed"]
    assert record["power"]["values"]["Total On-Chip Power (W)"] == 1.712
    assert record["power"]["values"]["Confidence Level"] == "Low"
    assert record["power"]["pl_dynamic_w"] == pytest.approx(1.564 - 1.466)
    assert "vectorless estimate" in record["power"]["source"]
    assert record["utilization"]["DSPs"] == {"used": 22.0, "available": 220.0, "pct": 10.0}
    assert record["fmax_estimate_mhz"] == pytest.approx(1000 / (10 - 1.234))
    assert record["fclk0_actual_mhz"] == 100.0 and record["clock_mhz"] == 100.0
    assert record["config_sha256"] and "git_commit" in record and record["seed"] == 1234
    assert all({"name", "ok", "value", "limit"} == set(c) for c in record["checks"])


def test_a_pass_writes_the_register_map_into_the_architecture_page(chk, tmp_path: Path) -> None:
    page = tmp_path / "architecture.md"
    before = (chk.REPO_ROOT / "docs" / "architecture.md").read_text()
    page.write_text(before + "\n## Later section\n\nKept.\n")
    status, _ = run(chk, write_build(tmp_path), tmp_path)
    assert status == 0
    text = page.read_text()
    head = before[: before.index("\n## Register map\n") + 1]
    assert text.startswith(head + "## Register map\n\nWritten by `hw/scripts/check_impl.py`")
    assert "| `seizure_accel_0` | `0x40000000` | `0x4000FFFF` |" in text
    assert "| `n_channels` | in | 4 | `0x20` |" in text
    assert "| `hw_version` | out | 32 | `0x80` |" in text
    assert "Not generated yet" not in text
    assert text.endswith("| `hw_version` | out | 32 | `0x80` |\n\n## Later section\n\nKept.\n")
    # A second pass rewrites the section in place.
    assert run(chk, write_build(tmp_path / "again"), tmp_path)[0] == 0
    assert page.read_text() == text


def test_a_failure_leaves_the_architecture_page_alone(chk, tmp_path: Path) -> None:
    page = tmp_path / "architecture.md"
    page.write_text((chk.REPO_ROOT / "docs" / "architecture.md").read_text())
    before = page.read_text()
    assert run(chk, write_build(tmp_path, timing=timing_rpt(wns=-0.5)), tmp_path)[0] == 1
    assert page.read_text() == before


def test_a_page_without_the_section_stops_with_status_2(chk, tmp_path: Path, capsys) -> None:
    (tmp_path / "architecture.md").write_text("# Architecture\n")
    status, report = run(chk, write_build(tmp_path), tmp_path)
    assert status == 2 and "**Gate: passed.**" in report
    assert "has no '## Register map' section" in capsys.readouterr().err


def test_the_utilisation_tables_are_read_by_their_first_rows(chk) -> None:
    util = chk.parse_utilization(utilization_rpt(star="*"))  # synthesis marks Slice LUTs*
    assert (util["Slice LUTs"].used, util["Slice LUTs"].available) == (12006, 53200)
    assert (util["LUT as Logic"].used, util["Block RAM Tile"].used) == (11204, 33.5)
    assert util["DSPs"].pct == pytest.approx(10.0)
    assert "Total" not in util  # the register summary is not a site-type table


def test_the_timing_report_is_read(chk) -> None:
    timing = chk.parse_timing(timing_rpt(wns=-0.25, counts={"no_input_delay": 3}))
    assert timing.summary == {"wns": -0.25, "tns_total": 38214, "whs": 0.019, "wpws": 3.75}
    assert timing.clocks == {"clk_fpga_0": 10.0}
    assert timing.check_timing["no_input_delay"] == 3
    assert len(timing.check_timing) == len(CHECKS)


@pytest.mark.parametrize(
    ("build", "failing"),
    [
        ({"timing": timing_rpt(wns=-0.012)}, "worst negative slack (setup)"),
        ({"timing": timing_rpt(whs=-0.004)}, "worst hold slack"),
        ({"timing": timing_rpt(wpws=-0.1)}, "worst pulse-width slack"),
        ({"timing": timing_rpt(endpoints=0)}, "timed endpoints"),
        ({"timing": timing_rpt(counts={"no_clock": 2})}, "check_timing no_clock"),
        (
            {"timing": timing_rpt(counts={"unconstrained_internal_endpoints": 64})},
            "check_timing unconstrained_internal_endpoints",
        ),
        ({"timing": timing_rpt(counts={"no_input_delay": 1})}, "check_timing no_input_delay"),
        ({"timing": timing_rpt(counts={"no_output_delay": 5})}, "check_timing no_output_delay"),
        ({"timing": timing_rpt(period=12.5)}, "clk_fpga_0 period (hw.clock_mhz = 100)"),
        # 80 MHz asked of dividers that cannot make it: the PS gives 1300 / 16 MHz.
        (
            {"build_info": BUILD_INFO.replace("100.000000", "81.250000")},
            "FCLK_CLK0 as the PS makes it (hw.clock_mhz = 100)",
        ),
        (
            {
                "build_info": BUILD_INFO.replace("100.000000", "unknown"),
                "handoff": hwh().replace('VALUE="100.000000"', 'VALUE="76.923080"'),
            },
            "FCLK_CLK0 as the PS makes it (hw.clock_mhz = 100)",
        ),
        (
            {
                "build_info": BUILD_INFO.replace("fclk0_actual_mhz: 100.000000\n", ""),
                "handoff": hwh().replace("PCW_ACT_FPGA0", "PCW_FPGA0_ACT"),
            },
            "FCLK_CLK0 as the PS makes it (hw.clock_mhz = 100)",
        ),
        ({"utilization": utilization_rpt(luts=31921)}, "LUT utilisation"),  # 60.002%
        ({"utilization": utilization_rpt(bram="84.5")}, "BRAM (36 Kb tiles) utilisation"),
        ({"utilization": utilization_rpt(dsps=111)}, "DSP utilisation"),  # 50.45%
        (
            {
                "handoff": hwh(
                    ranges={
                        "axi_dma_0": (0x8040_0000, 0x8040_FFFF, "M_AXI_GP1"),
                        "seizure_accel_0": (0x4000_0000, 0x4000_FFFF, "M_AXI_GP0"),
                    }
                )
            },
            "axi_dma_0 base address",
        ),
        (
            {"handoff": hwh(ranges={"axi_dma_0": (0x4040_0000, 0x4040_FFFF, "M_AXI_GP0")})},
            "seizure_accel_0 base address",
        ),
        (
            {
                "handoff": hwh(
                    ranges={
                        "axi_dma_0": (0x4000_0000, 0x4000_FFFF, "M_AXI_GP0"),
                        "seizure_accel_0": (0x4000_8000, 0x4001_7FFF, "M_AXI_GP0"),
                    }
                )
            },
            "the two ranges are apart",
        ),
        (
            {"driver": header(offsets={k: v for k, v in OFFSETS.items() if k != "n_channels"})},
            "H1's arguments in xseizure_accel_hw.h",
        ),
        ({"driver": header(widths={"mode": 8})}, "H1's arguments in xseizure_accel_hw.h"),
        (
            {"handoff": hwh(registers=OFFSETS | {"score": 0x48})},
            "seizure_accel_0's registers in the .hwh",
        ),
        ({"handoff": hwh(registers={})}, "seizure_accel_0's registers in the .hwh"),
    ],
)
def test_each_check_fails_alone(chk, tmp_path: Path, build: dict[str, str], failing: str) -> None:
    status, report = run(chk, write_build(tmp_path, **build), tmp_path)
    assert status == 1
    assert "**Gate: failed**" in report
    assert _failed(report) == [failing]


@pytest.mark.parametrize(
    "build",
    [
        {"utilization": utilization_rpt(luts=31920)},  # exactly 60%
        {"utilization": utilization_rpt(bram="84")},  # exactly 60%
        {"utilization": utilization_rpt(dsps=110)},  # exactly 50%
        {"timing": timing_rpt(wns=0.0, whs=0.0)},
        {"handoff": hwh(hex_offsets=True)},
        # Vivado could not say; the .hwh can.
        {"build_info": BUILD_INFO.replace("100.000000", "unknown")},
    ],
)
def test_the_limits_are_inclusive_and_offsets_may_be_hex(
    chk, tmp_path: Path, build: dict[str, str]
) -> None:
    status, report = run(chk, write_build(tmp_path, **build), tmp_path)
    assert status == 0, _failed(report)


def test_a_slower_clock_in_the_config_is_checked(chk, tmp_path: Path) -> None:
    build = write_build(
        tmp_path,
        timing=timing_rpt(period=12.5, wns=2.0),
        build_info=BUILD_INFO.replace("100", "80"),
    )
    status, report = run(chk, build, tmp_path, "--set", "hw.clock_mhz=80")
    assert status == 0, _failed(report)
    assert "Fmax estimate: 1000 / (12.500 - 2.000) = 95.2 MHz." in report


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("no_timing", "timing_summary.rpt"),
        ("no_check_timing", "check_timing has no"),
        ("no_summary", "no 'Design Timing Summary' section"),
        ("bad_hwh", "cannot read"),
        ("no_ps", "has no processing_system7 module"),
        ("no_power_total", "no Total On-Chip Power"),
        ("no_lut_row", "no 'Slice LUTs' row"),
        ("no_header", "run make ip"),
    ],
)
def test_missing_inputs_stop_with_status_2(
    chk, tmp_path: Path, capsys, change: str, message: str
) -> None:
    build = write_build(tmp_path)
    out = build / "out"
    reports = out / "reports"
    if change == "no_timing":
        (reports / "timing_summary.rpt").unlink()
    elif change == "no_check_timing":
        text = timing_rpt()
        (reports / "timing_summary.rpt").write_text(re.sub(r"checking \w+ \(\d+\)", "", text))
    elif change == "no_summary":
        (reports / "timing_summary.rpt").write_text(timing_rpt().replace("Design Timing", "Timing"))
    elif change == "bad_hwh":
        (out / "seizure_accel.hwh").write_text("<EDKSYSTEM><MODULES>")
    elif change == "no_ps":
        (out / "seizure_accel.hwh").write_text(hwh().replace("processing_system7", "ps"))
    elif change == "no_power_total":
        (reports / "power.rpt").write_text(POWER.replace("Total On-Chip", "On-Chip"))
    elif change == "no_lut_row":
        (reports / "utilization.rpt").write_text(utilization_rpt().replace("Slice LUTs", "LUTs"))
    elif change == "no_header":
        (build / "ip" / "drivers" / "seizure_accel_v1_0" / "src" / "xseizure_accel_hw.h").unlink()
    status, report = run(chk, build, tmp_path)
    assert status == 2 and report == ""
    assert message in capsys.readouterr().err


def test_the_exported_ips_header_comes_first(chk, tmp_path: Path) -> None:
    build = tmp_path / "build"
    hls = build / "hls" / "solution1" / "impl" / "misc" / "drivers" / "seizure_accel_v1_0" / "src"
    hls.mkdir(parents=True)
    (hls / "xseizure_accel_hw.h").write_text(header())
    assert chk.find_header(build) == hls / "xseizure_accel_hw.h"
    ip = build / "ip" / "drivers" / "seizure_accel_v1_0" / "src"
    ip.mkdir(parents=True)
    (ip / "xseizure_accel_hw.h").write_text(header())
    assert chk.find_header(build) == ip / "xseizure_accel_hw.h"


def test_the_header_and_hwh_parsers(chk) -> None:
    parsed = chk.parse_header(header())
    assert parsed == {name: (offset, WIDTHS.get(name, 32)) for name, offset in OFFSETS.items()}


def test_h1_args_are_the_spec_and_the_ips(chk, repo_root: Path) -> None:
    """The gate's table of control arguments is SPEC.md's H1 table and the s_axilite
    arguments of the IP's top function, with their directions and widths."""
    spec = (repo_root / "SPEC.md").read_text(encoding="utf-8")
    h1 = spec[spec.index("**H1 — Control arguments.**") : spec.index("**H2 — Modes.**")]
    from_spec = {
        m.group(1): (m.group(2), int(m.group(3)))
        for m in re.finditer(r"^\| `(\w+)` \| (in|out) \| u?int(\d+) \|", h1, re.M)
    }
    assert from_spec == chk.H1_ARGS
    source = (repo_root / "hw" / "hls" / "src" / "seizure_accel.cpp").read_text(encoding="utf-8")
    signature = source[
        source.index("void seizure_accel(") : source.index("{", source.index("void seizure_accel("))
    ]
    from_cpp = {
        m.group(3): ("out" if m.group(2) else "in", int(m.group(1)))
        for m in re.finditer(r"(?<!volatile )ap_u?int<(\d+)>\s*(&?)\s*(\w+)", signature)
    }
    assert from_cpp == chk.H1_ARGS
    pragmas = set(re.findall(r"mode = s_axilite port = (\w+) bundle = control", source))
    assert pragmas == set(chk.H1_ARGS) | {"return"}
