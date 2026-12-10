"""The synthesis budget check (SPEC.md, Task 7.9) on synthetic Vitis HLS reports.

The reports follow the layout ``csynth_design`` writes in Vitis HLS 2022.x: ``csynth.xml``
for the whole design and ``<module>_csynth.xml`` per module, pipelined loops in
``<function>_Pipeline_<label>`` modules. The real reports come only from a Vitis machine
(decisions D1, O1), so this pins the parser's reading of them.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from seizure.config import load_config

V1_8CH_N9 = 34_880  # N9's v1 cycles at 16 MACs per clock, with 8 input channels


@pytest.fixture(scope="module")
def chk(repo_root: Path):
    """``hw/scripts/check_hls_report.py``, imported as a module of its own."""
    path = repo_root / "hw" / "scripts" / "check_hls_report.py"
    spec = importlib.util.spec_from_file_location("hw_check_hls_report", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


@pytest.fixture(scope="module")
def params(repo_root: Path) -> dict[str, int]:
    path = repo_root / "hw" / "scripts" / "gen_params.py"
    spec = importlib.util.spec_from_file_location("hw_gen_params_for_report", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.params(load_config(repo_root / "configs" / "default.yaml"))


def _top(dsp: str, bram: str, lut: str, ff: str, clock: str, latency: str) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<profile>
  <ReportVersion><Version>2022.2</Version></ReportVersion>
  <UserAssignments><TopModelName>seizure_accel</TopModelName>
    <TargetClockPeriod>10.00</TargetClockPeriod><ClockUncertainty>1.25</ClockUncertainty>
  </UserAssignments>
  <PerformanceEstimates>
    <SummaryOfTimingAnalysis><unit>ns</unit>
      <EstimatedClockPeriod>{clock}</EstimatedClockPeriod></SummaryOfTimingAnalysis>
    <SummaryOfOverallLatency><unit>clock cycles</unit>
      <Best-caseLatency>3</Best-caseLatency><Worst-caseLatency>{latency}</Worst-caseLatency>
    </SummaryOfOverallLatency>
  </PerformanceEstimates>
  <AreaEstimates>
    <Resources><BRAM_18K>{bram}</BRAM_18K><DSP>{dsp}</DSP><FF>{ff}</FF><LUT>{lut}</LUT>
      <URAM>0</URAM></Resources>
    <AvailableResources><BRAM_18K>280</BRAM_18K><DSP>220</DSP><FF>106400</FF>
      <LUT>53200</LUT><URAM>0</URAM></AvailableResources>
  </AreaEstimates>
</profile>
"""


def _module(latency: int, loops: dict[str, str] | None = None, outer: str | None = None) -> str:
    body = "".join(
        f"<{label}><TripCount>64</TripCount><Latency>70</Latency><PipelineII>{ii}</PipelineII>"
        f"<PipelineDepth>6</PipelineDepth></{label}>"
        for label, ii in (loops or {}).items()
    )
    if outer:
        body = f"<{outer}><TripCount>2</TripCount><Latency>140</Latency>{body}</{outer}>"
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<profile><PerformanceEstimates>
  <SummaryOfOverallLatency><Worst-caseLatency>{latency}</Worst-caseLatency></SummaryOfOverallLatency>
  <SummaryOfLoopLatency>{body}</SummaryOfLoopLatency>
</PerformanceEstimates></profile>
"""


def write_report(
    d: Path,
    *,
    dsp: str = "28",
    bram: str = "40",
    lut: str = "16000",
    ff: str = "14000",
    clock: str = "7.300",
    latency: str = "73000",
    conv_ii: str = "1",
    conv1_latency: int = 14_360,
    drop_loop: str | None = None,
) -> Path:
    """A plausible report of the v1 IP at 8 channels, within budget unless told otherwise."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "csynth.xml").write_text(_top(dsp, bram, lut, ff, clock, latency), encoding="utf-8")
    conv = {
        "conv_layer_8_16_7_2_1_3_512_256_true_s": conv1_latency,
        "conv_layer_16_32_5_2_1_2_128_64_false_s": 10_262,
        "conv_layer_32_32_5_1_4_8_32_32_false_s": 10_262,
    }
    for name, lat in conv.items():
        (d / f"{name}_csynth.xml").write_text(_module(lat), encoding="utf-8")
        loops = {} if drop_loop == "CONV_MAC" else {"CONV_MAC": conv_ii}
        pipe = d / f"{name}_Pipeline_CONV_MAC_csynth.xml"
        pipe.write_text(_module(lat - 2, loops), encoding="utf-8")
    for name, lat in {"max_pool_16_256_2_s": 262, "max_pool_32_64_2_s": 134}.items():
        loops = {} if drop_loop == "POOL_PASS" else {"POOL_PASS": "1"}
        (d / f"{name}_csynth.xml").write_text(_module(lat, loops), encoding="utf-8")
    head_loops = {k: "1" for k in ("FC",) if k != drop_loop}
    (d / "head_csynth.xml").write_text(_module(112, head_loops), encoding="utf-8")
    gap = {} if drop_loop == "GAP" else {"GAP": "1"}
    (d / "head_Pipeline_GAP_csynth.xml").write_text(
        _module(70, gap, outer="GAP_GROUPS"), encoding="utf-8"
    )
    (d / "filter_window_csynth.xml").write_text(_module(32_790, {"FILTER": "8"}), encoding="utf-8")
    return d


def test_a_report_within_budget_passes(chk, params, tmp_path: Path) -> None:
    results, loops = chk.checks(write_report(tmp_path / "r"), params)
    assert loops == []
    assert all(c.ok for c in results), [c for c in results if not c.ok]
    by_name = {c.name.split(" (")[0]: c for c in results}
    assert by_name["BRAM36"].value == 20  # 40 BRAM_18K
    assert by_name["CNN cycles"].limit == pytest.approx(V1_8CH_N9 * 1.1)
    assert by_name["CNN cycles"].value == 14_360 + 2 * 10_262 + 262 + 134 + 112


def test_main_exit_status(chk, tmp_path: Path, capsys) -> None:
    ok = write_report(tmp_path / "ok")
    assert chk.main(["--report-dir", str(ok)]) == 0
    assert "within budget" in capsys.readouterr().out
    over = write_report(tmp_path / "over", lut="25001")
    assert chk.main(["--report-dir", str(over)]) == 1
    assert chk.main(["--report-dir", str(tmp_path / "missing")]) == 2


@pytest.mark.parametrize(
    ("field", "value", "check"),
    [
        ("dsp", "41", "DSP"),
        ("bram", "82", "BRAM36"),
        ("lut", "25001", "LUT"),
        ("ff", "30001", "FF"),
        ("clock", "8.760", "estimated clock"),
        ("latency", "100001", "worst-case latency of a call"),
    ],
)
def test_each_budget_line_fails_alone(chk, params, tmp_path, field, value, check) -> None:
    results, loops = chk.checks(write_report(tmp_path / "r", **{field: value}), params)
    assert loops == []
    assert [c.name for c in results if not c.ok] == [check]


def test_older_reports_name_dsp_dsp48e(chk, params, tmp_path: Path) -> None:
    d = write_report(tmp_path / "r", dsp="41")
    top = d / "csynth.xml"
    top.write_text(top.read_text("utf-8").replace("DSP>", "DSP48E>"), encoding="utf-8")
    results, _ = chk.checks(d, params)
    assert [c.name for c in results if not c.ok] == ["DSP"]


def test_cnn_loops_must_reach_ii_1(chk, params, tmp_path: Path) -> None:
    _, loops = chk.checks(write_report(tmp_path / "r", conv_ii="2"), params)
    assert len(loops) == 3 and all("CONV_MAC has II 2" in x for x in loops)


@pytest.mark.parametrize("label", ["CONV_MAC", "POOL_PASS", "GAP", "FC"])
def test_a_missing_cnn_loop_is_a_problem(chk, params, tmp_path: Path, label: str) -> None:
    _, loops = chk.checks(write_report(tmp_path / "r", drop_loop=label), params)
    assert loops == [f"no loop {label} in any module report"]


def test_cnn_cycles_beyond_ten_percent_of_n9_fail(chk, params, tmp_path: Path) -> None:
    results, _ = chk.checks(write_report(tmp_path / "r", conv1_latency=18_000), params)
    assert [c.name for c in results if not c.ok] == [f"CNN cycles (N9: {V1_8CH_N9:,})"]


def test_undefined_latency_is_a_report_error(chk, params, tmp_path: Path) -> None:
    with pytest.raises(chk.ReportError, match="LOOP_TRIPCOUNT"):
        chk.checks(write_report(tmp_path / "r", latency="undef"), params)


def test_n9_cycles_of_the_default_build(chk, params) -> None:
    assert chk.n9_cycles(params) == V1_8CH_N9
