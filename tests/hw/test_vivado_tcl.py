"""The Vivado scripts (SPEC.md, Tasks 8.1 and 8.2) under tclsh, with stand-ins for Vivado.

``hw/vivado/build_bd.tcl`` and ``build_bitstream.tcl`` run under ``tclsh`` with
``tests/hw/vivado_stub.tcl``, which logs every Vivado call, property and connection and
models each block's pins (decisions D82, D83). These tests pin what the scripts ask of
Vivado: the cells and their settings (H7, Task 8.1), every connection, where the Zynq
PS's settings come from, the runs, and the files they leave. Whether Vivado accepts it
all shows only on a Vivado machine.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pytest

from seizure.config import load_config

TCLSH = shutil.which("tclsh")
BOARD_PART = "tul.com.tw:pynq-z2:part0:1.0"
OTHER_BOARD = "xilinx.com:zc702:part0:1.3"
PRESET = """\
proc apply_preset {IPINST} {
    return [dict create CONFIG.PCW_CRYSTAL_PERIPHERAL_FREQMHZ {50} \\
        CONFIG.PCW_UART0_PERIPHERAL_ENABLE {1}]
}
"""
PS7 = "/processing_system7_0"


@dataclass(frozen=True)
class TclRun:
    """One script's run: its exit status, output and the stand-ins' log."""

    status: int
    stdout: str
    stderr: str
    records: tuple[tuple[str, ...], ...]

    def of(self, kind: str) -> list[tuple[str, ...]]:
        return [r[1:] for r in self.records if r[0] == kind]

    def calls(self, command: str) -> list[tuple[str, ...]]:
        return [r[1:] for r in self.of("CALL") if r[0] == command]

    def index(self, kind: str, first: str) -> int:
        """Position in the log of the first record of this kind starting with ``first``."""
        for i, r in enumerate(self.records):
            if r[0] == kind and len(r) > 1 and r[1] == first:
                return i
        raise AssertionError(f"no {kind} record for {first}")

    def props(self, obj: str) -> dict[str, str]:
        return {key: value for o, key, value in self.of("PROP") if o == obj}

    def net_of(self, pin: str) -> set[str]:
        nets = [set(r) for r in self.of("NET") if pin in r]
        assert len(nets) == 1, f"{pin} is on {len(nets)} nets"
        return nets[0]

    def model(self, kind: str) -> dict[str, list[str]]:
        """The stand-ins' pins (``PINS``) or interface pins (``INTFS``) of every cell."""
        return {r[0]: [f"/{r[0]}/{p}" for p in r[1:]] for r in self.of(kind)}


def _options(args: tuple[str, ...]) -> dict[str, str]:
    """``-name value`` pairs of a logged call."""
    return {a: args[i + 1] for i, a in enumerate(args[:-1]) if a.startswith("-")}


@pytest.fixture(scope="module")
def gen(repo_root: Path):
    """``hw/scripts/gen_params.py``, imported as a module of its own."""
    path = repo_root / "hw" / "scripts" / "gen_params.py"
    spec = importlib.util.spec_from_file_location("hw_gen_params_for_vivado", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


@pytest.fixture(scope="module")
def make_root(repo_root: Path, gen, default_config_path: Path):
    """A stand-in checkout: the Vivado parameters from the config, an exported IP and the
    counter's source, each of which a test can leave out."""

    def make(
        base: Path,
        overrides: tuple[str, ...] = (),
        *,
        params: bool = True,
        ip: bool = True,
        preset: str | None = None,
    ) -> Path:
        root = base / "repo"
        (root / "hw" / "build" / "ip").mkdir(parents=True)
        (root / "hw" / "rtl").mkdir(parents=True)
        shutil.copy(repo_root / "hw" / "rtl" / "cycle_counter.v", root / "hw" / "rtl")
        if ip:
            (root / "hw" / "build" / "ip" / "component.xml").write_text("<component/>\n")
        if params:
            cfg = load_config(default_config_path, list(overrides))
            (root / "hw" / "build" / "vivado_params.tcl").write_text(gen.render_vivado_tcl(cfg))
        if preset is not None:
            (root / "hw" / "vivado").mkdir(parents=True)
            (root / "hw" / "vivado" / "pynq_z2_ps7_preset.tcl").write_text(preset)
        return root.resolve()

    return make


@pytest.fixture(scope="module")
def run_tcl(repo_root: Path):
    """Run ``hw/vivado/<script>.tcl`` under tclsh with the stand-ins, HOME in ``base``."""
    assert TCLSH is not None, (
        "tclsh not found: install Tcl (Ubuntu: apt-get install tcl). These tests run the "
        "Vivado scripts under it."
    )

    def run(script: str, root: Path, base: Path, **env: str) -> TclRun:
        log = base / f"{script}.log"
        environ = {k: v for k, v in os.environ.items() if not k.startswith(("VIVADO_", "STUB_"))}
        environ.update(HOME=str(base / "home"), VIVADO_ROOT=str(root), **env)
        proc = subprocess.run(
            [
                TCLSH,
                str(repo_root / "tests" / "hw" / "vivado_stub.tcl"),
                str(repo_root / "hw" / "vivado" / f"{script}.tcl"),
                str(log),
            ],
            env=environ,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        lines = log.read_text().splitlines() if log.exists() else []
        records = tuple(tuple(line.split("\t")) for line in lines)
        return TclRun(proc.returncode, proc.stdout, proc.stderr, records)

    return run


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory, make_root, run_tcl):
    """build_bd.tcl, then build_bitstream.tcl, finding the PYNQ-Z2's board files in
    VIVADO_BOARD_REPO next to another board's."""
    base = tmp_path_factory.mktemp("vivado").resolve()
    root = make_root(base)
    boards = base / "boards"
    boards.mkdir()
    bd = run_tcl(
        "build_bd",
        root,
        base,
        VIVADO_BOARD_REPO=str(boards),
        STUB_BOARD_PARTS=f"{OTHER_BOARD} {BOARD_PART}",
    )
    bit = run_tcl("build_bitstream", root, base)
    return root, boards, bd, bit


def test_both_scripts_complete(built) -> None:
    _, _, bd, bit = built
    for run in (bd, bit):
        assert run.status == 0, run.stderr
        assert run.of("EXIT") == [("0",)] and not run.of("ERROR")


def test_the_board_files_give_the_board_part(built) -> None:
    root, boards, bd, _ = built
    assert bd.calls("set_param") == [("board.repoPaths", str(boards))]
    assert bd.index("CALL", "set_param") < bd.index("CALL", "create_project")
    project = str(root / "hw" / "build" / "vivado")
    assert bd.calls("create_project") == [
        ("seizure_accel", project, "-part", "xc7z020clg400-1", "-force")
    ]
    assert bd.props("seizure_accel")["board_part"] == BOARD_PART
    (automation,) = bd.calls("apply_bd_automation")
    options = _options(automation)
    assert options["-rule"] == "xilinx.com:bd_rule:processing_system7"
    assert 'apply_board_preset "1"' in options["-config"]
    assert 'make_external "FIXED_IO, DDR"' in options["-config"]
    info = (root / "hw" / "build" / "out" / "reports" / "build_info.txt").read_text()
    assert f"ps7_settings: board files {BOARD_PART}\n" in info


def test_the_cells_are_h7s(built) -> None:
    _, _, bd, _ = built
    assert dict(bd.of("CELL")) == {
        "processing_system7_0": "processing_system7",
        "axi_dma_0": "axi_dma",
        "seizure_accel_0": "seizure_accel",
        "cycle_counter_0": "cycle_counter",
        "ctrl_interconnect": "axi_interconnect",
        "mem_smartconnect": "smartconnect",
        "irq_concat": "xlconcat",
        "rst_fclk0": "proc_sys_reset",
    }
    (counter,) = [c for c in bd.calls("create_bd_cell") if c[-1] == "cycle_counter_0"]
    assert _options(counter) == {"-type": "module", "-reference": "cycle_counter"}


def test_the_zynq_ps(built, default_config_path: Path) -> None:
    _, _, bd, _ = built
    clock = f"{load_config(default_config_path).hw.clock_mhz:g}"
    assert bd.props(PS7) == {
        "CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ": clock,
        "CONFIG.PCW_USE_M_AXI_GP0": "1",
        "CONFIG.PCW_USE_S_AXI_HP0": "1",
        "CONFIG.PCW_S_AXI_HP0_DATA_WIDTH": "64",
        "CONFIG.PCW_USE_FABRIC_INTERRUPT": "1",
        "CONFIG.PCW_IRQ_F2P_INTR": "1",
    }
    # The board's preset comes first, so these settings are not overwritten.
    assert bd.index("CALL", "apply_bd_automation") < bd.index("PROP", PS7)


def test_the_dma_is_in_simple_mode_with_h7s_length(built) -> None:
    _, _, bd, _ = built
    assert bd.props("/axi_dma_0") == {
        "CONFIG.c_include_sg": "0",
        "CONFIG.c_sg_length_width": "23",
        "CONFIG.c_include_mm2s": "1",
        "CONFIG.c_include_s2mm": "1",
        "CONFIG.c_m_axis_mm2s_tdata_width": "32",
        "CONFIG.c_s_axis_s2mm_tdata_width": "32",
        "CONFIG.c_mm2s_burst_size": "16",
        "CONFIG.c_s2mm_burst_size": "16",
    }


def test_the_axi_paths_and_streams(built) -> None:
    _, _, bd, _ = built
    assert {frozenset(r) for r in bd.of("INTF")} == {
        frozenset(pair)
        for pair in [
            (f"{PS7}/M_AXI_GP0", "/ctrl_interconnect/S00_AXI"),
            ("/ctrl_interconnect/M00_AXI", "/axi_dma_0/S_AXI_LITE"),
            ("/ctrl_interconnect/M01_AXI", "/seizure_accel_0/s_axi_control"),
            ("/axi_dma_0/M_AXI_MM2S", "/mem_smartconnect/S00_AXI"),
            ("/axi_dma_0/M_AXI_S2MM", "/mem_smartconnect/S01_AXI"),
            ("/mem_smartconnect/M00_AXI", f"{PS7}/S_AXI_HP0"),
            ("/axi_dma_0/M_AXIS_MM2S", "/seizure_accel_0/s_in"),
            ("/seizure_accel_0/s_out", "/axi_dma_0/S_AXIS_S2MM"),
        ]
    }
    assert len(bd.of("INTF")) == 8


def test_one_clock_drives_every_block(built) -> None:
    _, _, bd, _ = built
    pins = [p for cell in bd.model("PINS").values() for p in cell]
    clocks = {p for p in pins if re.search(r"(?i)clk0?$", p.rsplit("/", 1)[1])}
    assert len(clocks) == 14
    assert bd.net_of(f"{PS7}/FCLK_CLK0") == clocks


def test_one_reset(built) -> None:
    _, _, bd, _ = built
    assert bd.net_of(f"{PS7}/FCLK_RESET0_N") == {f"{PS7}/FCLK_RESET0_N", "/rst_fclk0/ext_reset_in"}
    assert bd.net_of("/rst_fclk0/interconnect_aresetn") == {
        "/rst_fclk0/interconnect_aresetn",
        "/ctrl_interconnect/ARESETN",
    }
    assert bd.net_of("/rst_fclk0/peripheral_aresetn") == {
        "/rst_fclk0/peripheral_aresetn",
        "/ctrl_interconnect/S00_ARESETN",
        "/ctrl_interconnect/M00_ARESETN",
        "/ctrl_interconnect/M01_ARESETN",
        "/mem_smartconnect/aresetn",
        "/axi_dma_0/axi_resetn",
        "/seizure_accel_0/ap_rst_n",
        "/cycle_counter_0/rst_n",
    }


def test_the_interrupts_and_the_timestamp(built) -> None:
    _, _, bd, _ = built
    assert bd.net_of("/irq_concat/In0") == {"/irq_concat/In0", "/axi_dma_0/mm2s_introut"}
    assert bd.net_of("/irq_concat/In1") == {"/irq_concat/In1", "/axi_dma_0/s2mm_introut"}
    assert bd.net_of("/irq_concat/In2") == {"/irq_concat/In2", "/seizure_accel_0/interrupt"}
    assert bd.net_of("/irq_concat/dout") == {"/irq_concat/dout", f"{PS7}/IRQ_F2P"}
    assert bd.net_of("/seizure_accel_0/timestamp") == {
        "/seizure_accel_0/timestamp",
        "/cycle_counter_0/count",
    }


def test_every_pin_is_connected_once(built) -> None:
    """Every modelled pin is on one net, but the reset block's unused ones; every interface
    pin is on one connection, but the PS's DDR and fixed I/O, which become ports."""
    _, _, bd, _ = built
    unused = {
        f"/rst_fclk0/{p}"
        for p in (
            "aux_reset_in",
            "mb_debug_sys_rst",
            "dcm_locked",
            "mb_reset",
            "bus_struct_reset",
            "peripheral_reset",
        )
    }
    on_nets = Counter(p for net in bd.of("NET") for p in net)
    pins = {p for cell in bd.model("PINS").values() for p in cell}
    assert set(on_nets) == pins - unused
    assert set(on_nets.values()) == {1}
    connected = Counter(p for pair in bd.of("INTF") for p in pair)
    intfs = {p for cell in bd.model("INTFS").values() for p in cell}
    assert set(connected) == intfs - {f"{PS7}/DDR", f"{PS7}/FIXED_IO"}
    assert set(connected.values()) == {1}


def test_addresses_validation_then_the_wrapper(built) -> None:
    _, _, bd, _ = built
    last_connection = max(i for i, r in enumerate(bd.records) if r[0] in ("NET", "INTF"))
    order = [
        bd.index("CALL", c)
        for c in ("assign_bd_address", "validate_bd_design", "save_bd_design", "make_wrapper")
    ]
    assert last_connection < order[0] and order == sorted(order)
    added = [Path(f[-1]).name for f in bd.calls("add_files")]
    assert added == ["cycle_counter.v", "seizure_bd_wrapper.v"]
    assert bd.props("sources_1") == {"top": "seizure_bd_wrapper"}
    assert bd.calls("close_project") == [()]


def test_the_bitstream_run(built) -> None:
    root, _, _, bit = built
    assert bit.props("impl_1") == {"strategy": "Vivado Implementation Defaults"}
    assert bit.calls("reset_run") == [("synth_1",)]
    assert bit.calls("launch_runs") == [
        ("synth_1", "-jobs", "4"),
        ("impl_1", "-to_step", "write_bitstream", "-jobs", "4"),
    ]
    assert bit.index("CALL", "open_run") < bit.index("CALL", "report_utilization")
    out = root / "hw" / "build" / "out"
    assert (out / "seizure_accel.bit").read_text() == "stub bitstream\n"
    assert (out / "seizure_accel.hwh").read_text() == "stub handoff\n"
    for report in ("utilization", "timing_summary", "power"):
        assert (out / "reports" / f"{report}.rpt").is_file()
    assert _options(bit.calls("report_timing_summary")[0])["-max_paths"] == "10"
    # Copying the overlay to hw/build/ is make's step, after the gate (D83).
    assert not (root / "hw" / "build" / "seizure_accel.bit").exists()
    info = (out / "reports" / "build_info.txt").read_text().splitlines()
    assert [line.split(":")[0] for line in info] == [
        "vivado",
        "part",
        "ps7_settings",
        "fclk0_mhz",
        "fclk0_actual_mhz",
        "impl_strategy",
        "jobs",
    ]
    assert info[3:5] == ["fclk0_mhz: 100", "fclk0_actual_mhz: 100.000000"]


@pytest.mark.parametrize("with_board_files", [False, True])
def test_the_preset_when_there_are_no_board_files(
    tmp_path: Path, make_root, run_tcl, with_board_files: bool
) -> None:
    root = make_root(tmp_path, preset=PRESET)
    env = {"STUB_BOARD_PARTS": BOARD_PART} if with_board_files else {}
    bd = run_tcl("build_bd", root, tmp_path, **env)
    assert bd.status == 0, bd.stderr
    info = (root / "hw" / "build" / "out" / "reports" / "build_info.txt").read_text()
    (automation,) = bd.calls("apply_bd_automation")
    if with_board_files:  # the board files win
        assert f"ps7_settings: board files {BOARD_PART}\n" in info
        assert "CONFIG.PCW_CRYSTAL_PERIPHERAL_FREQMHZ" not in bd.props(PS7)
        return
    assert "ps7_settings: preset hw/vivado/pynq_z2_ps7_preset.tcl\n" in info
    assert "board_part" not in bd.props("seizure_accel")
    assert 'apply_board_preset "0"' in _options(automation)["-config"]
    props = [r for r in bd.of("PROP") if r[0] == PS7]
    keys = [key for _, key, _ in props]
    assert keys.index("CONFIG.PCW_CRYSTAL_PERIPHERAL_FREQMHZ") < keys.index(
        "CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ"
    )
    assert bd.props(PS7)["CONFIG.PCW_UART0_PERIPHERAL_ENABLE"] == "1"


def test_the_store_vivado_installs_into_is_searched(tmp_path: Path, make_root, run_tcl) -> None:
    root = make_root(tmp_path)
    store = tmp_path / "home" / ".Xilinx" / "Vivado" / "2023.1" / "xhub" / "board_store"
    store.mkdir(parents=True)
    bd = run_tcl("build_bd", root, tmp_path, STUB_BOARD_PARTS=BOARD_PART)
    assert bd.status == 0, bd.stderr
    assert bd.calls("set_param") == [("board.repoPaths", str(store.resolve()))]


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("no_settings", "Vivado found no pynq-z2 board files"),
        ("bad_preset", "defines no proc apply_preset"),
        ("no_params", "run make hls-params first"),
        ("no_ip", "run make ip (Phase 7) first"),
        ("bad_board_repo", "which is not a directory"),
        ("whitespace", "contains whitespace"),
    ],
)
def test_build_bd_refuses(tmp_path: Path, make_root, run_tcl, case: str, message: str) -> None:
    env = {"STUB_BOARD_PARTS": BOARD_PART}
    base = tmp_path
    if case == "whitespace":
        base = tmp_path / "with space"
        base.mkdir()
    kwargs: dict[str, object] = {
        "no_params": {"params": False},
        "no_ip": {"ip": False},
        "bad_preset": {"preset": "set nothing 1\n"},
    }.get(case, {})
    root = make_root(base, **kwargs)
    if case in ("no_settings", "bad_preset"):
        env = {}
    if case == "bad_board_repo":
        env["VIVADO_BOARD_REPO"] = str(tmp_path / "missing")
    bd = run_tcl("build_bd", root, tmp_path, **env)
    assert bd.status == 2 and bd.of("EXIT") == [("2",)]
    assert message in bd.stderr
    if case == "no_settings":
        assert "pynq_z2_ps7_preset.tcl" in bd.stderr
    assert not bd.calls("create_bd_design") or case == "bad_preset"


def test_the_strategy_and_clock_come_from_the_config(tmp_path: Path, make_root, run_tcl) -> None:
    root = make_root(tmp_path, ("hw.impl_strategy=Performance_Explore", "hw.clock_mhz=80"))
    bd = run_tcl("build_bd", root, tmp_path, STUB_BOARD_PARTS=BOARD_PART)
    bit = run_tcl("build_bitstream", root, tmp_path)
    assert bd.status == 0 and bit.status == 0, bd.stderr + bit.stderr
    assert bd.props(PS7)["CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ"] == "80"
    assert bit.props("impl_1") == {"strategy": "Performance_Explore"}


@pytest.mark.parametrize("failing", ["synth_1", "impl_1"])
def test_a_failed_run_stops_before_any_overlay(
    tmp_path: Path, make_root, run_tcl, failing: str
) -> None:
    root = make_root(tmp_path)
    assert run_tcl("build_bd", root, tmp_path, STUB_BOARD_PARTS=BOARD_PART).status == 0
    bit = run_tcl("build_bitstream", root, tmp_path, STUB_FAIL_RUN=failing)
    assert bit.status == 2
    assert f"{failing} did not complete" in bit.stderr and "runme.log" in bit.stderr
    assert not (root / "hw" / "build" / "out" / "seizure_accel.bit").exists()
    launched = [c[0] for c in bit.calls("launch_runs")]
    assert launched == (["synth_1"] if failing == "synth_1" else ["synth_1", "impl_1"])


def test_the_bitstream_needs_the_block_design(tmp_path: Path, make_root, run_tcl) -> None:
    bit = run_tcl("build_bitstream", make_root(tmp_path), tmp_path)
    assert bit.status == 2 and "run build_bd.tcl first" in bit.stderr
    assert not bit.calls("open_project")
