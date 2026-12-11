"""The HLS parameter header (SPEC.md, Task 7.1) against N9 and the config.

``hw/scripts/gen_params.py`` writes ``hw/hls/include/accel_params.h``. Its layer table must
give N9's parameter counts, weight bytes, MACs and cycles at 16 MACs per clock for every
variant; the default build must be v1 at 8 channels with the blob size of H4; and the
committed header must be what the script writes from the default config.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from seizure.config import config_hash, load_config
from seizure.golden.arch import HW_VERSION
from seizure.golden.blob import blob_words

# N9, for 4 channels and 512 samples: parameters, weight bytes, MACs, cycles at 16 MACs.
N9 = {
    "v0": (6_226, 6_144, 376_896, 23_616),
    "v1": (8_274, 8_192, 442_432, 27_712),
    "v2": (7_762, 7_680, 770_112, 48_192),
}
VARIANT_CONFIGS = {
    "v0": "configs/experiments/model_v0.yaml",
    "v1": "configs/default.yaml",
    "v2": "configs/experiments/model_v2.yaml",
}
N_LAYERS = 3
FC_WEIGHTS = 2 * 32  # N6: two logits from 32 averaged channels


@pytest.fixture(scope="module")
def gen(repo_root: Path):
    """``hw/scripts/gen_params.py``, imported as a module of its own."""
    path = repo_root / "hw" / "scripts" / "gen_params.py"
    spec = importlib.util.spec_from_file_location("hw_gen_params", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


def n9_figures(p: dict[str, int], n_channels: int) -> tuple[int, int, int, int]:
    """Parameters, weight bytes, MACs and cycles from the header's layer table, with the
    first layer's inputs set to ``n_channels`` (the header sizes it for ``MAX_CH``)."""
    params = weight_bytes = macs = cycles = 0
    for i in range(1, N_LAYERS + 1):
        cin = n_channels if i == 1 else p[f"L{i}_CIN"]
        cout, k, lout = p[f"L{i}_COUT"], p[f"L{i}_K"], p[f"L{i}_LOUT"]
        weight_bytes += cout * cin * k
        params += cout * cin * k + cout
        macs += lout * cout * cin * k
        cycles += lout * (cout // p["PAR"]) * cin * k
    weight_bytes += FC_WEIGHTS
    params += FC_WEIGHTS + p["N_CLASSES"]
    macs += FC_WEIGHTS
    cycles += FC_WEIGHTS
    return params, weight_bytes, macs, cycles


@pytest.mark.parametrize("variant", sorted(N9))
def test_layer_table_matches_n9(gen, repo_root: Path, variant: str) -> None:
    cfg = load_config(repo_root / VARIANT_CONFIGS[variant])
    assert cfg.model.variant == variant
    p = gen.params(cfg)
    assert n9_figures(p, 4) == N9[variant]
    # Every variant ends with 32 channels of 32 samples, so the average is a 5-bit shift.
    assert p["L3_COUT"] == p["HEAD_CH"] == 32
    assert p["L3_LOUT"] // p["L3_POOL"] == p["HEAD_LEN"] == 32
    assert p["HEAD_SHIFT"] == 5


def test_default_header_is_v1_at_eight_channels(gen, default_config_path: Path) -> None:
    p = gen.params(load_config(default_config_path))
    assert (p["ARCH_ID"], p["MAX_CH"], p["WIN"], p["PAR"]) == (1, 8, 512, 16)
    assert p["HW_VERSION"] == HW_VERSION == 0x0001_0000
    assert p["SETTLE_SAMPLES"] == 30 * 256
    assert p["BLOB_MAX_WORDS"] == blob_words(1, 8) == 2_267
    # N9's v1 shapes: 4x512 -> conv1 16x256 -> pool 16x128 -> conv2 32x64 -> pool 32x32
    # -> conv3 32x32.
    shapes = [
        (p[f"L{i}_LIN"], p[f"L{i}_COUT"], p[f"L{i}_LOUT"], p[f"L{i}_LOUT"] // p[f"L{i}_POOL"])
        for i in (1, 2, 3)
    ]
    assert shapes == [(512, 16, 256, 128), (128, 32, 64, 32), (32, 32, 32, 32)]
    assert [p[f"L{i}_PAD"] for i in (1, 2, 3)] == [3, 2, 8]  # D (K - 1) / 2
    # With 8 channels v1 has 8,722 parameters (N9); conv1's MACs double.
    params, _, _, cycles = n9_figures(p, 8)
    assert params == 8_722
    assert cycles == 34_880
    assert (p["COEF_BITS"], p["STATE_BITS"], p["FPROD_BITS"]) == (26, 40, 72)
    assert p["ACT_BYTES"] == 4_096 and p["BANK_DEPTH"] * p["PAR"] == 4_096


def test_committed_header_is_current(gen, repo_root: Path, default_config_path: Path) -> None:
    """The header in git is the script's output for the default config: regenerate it
    (``make hls-params``) after changing the config."""
    committed = (repo_root / "hw" / "hls" / "include" / "accel_params.h").read_text("utf-8")
    assert committed == gen.render(load_config(default_config_path), "configs/default.yaml")


def test_header_defines_what_the_spec_lists(gen, default_config_path: Path) -> None:
    text = gen.render(load_config(default_config_path), "configs/default.yaml")
    names = set(re.findall(r"^#define (\w+) ", text, re.MULTILINE))
    spec = {"ARCH_ID", "MAX_CH", "WIN", "PAR", "HW_VERSION", "SETTLE_SAMPLES", "BLOB_MAX_WORDS"}
    spec |= {f"L{i}_{key}" for i in (1, 2, 3) for key in gen.LAYER_KEYS}
    assert spec <= names
    assert "#define HW_VERSION 0x00010000\n" in text


def test_main_writes_header_and_tcl_only_when_changed(
    gen, tmp_path: Path, default_config_path: Path
) -> None:
    header, tcl = tmp_path / "accel_params.h", tmp_path / "hls_params.tcl"
    vivado = tmp_path / "vivado_params.tcl"
    args = ["--config", str(default_config_path), "--out", str(header), "--tcl", str(tcl)]
    args += ["--vivado-tcl", str(vivado)]
    assert gen.main(args) == 0
    assert "#define PAR 16" in header.read_text("utf-8")
    assert tcl.read_text("utf-8").splitlines()[1:] == [
        "set HLS_PART xc7z020clg400-1",
        "set HLS_CLOCK_NS 10",
    ]
    assert vivado.read_text("utf-8").splitlines()[1:] == [
        "set VIVADO_PART xc7z020clg400-1",
        "set VIVADO_BOARD pynq-z2",
        "set VIVADO_FCLK_MHZ 100",
        "set VIVADO_IMPL_STRATEGY {Vivado Implementation Defaults}",
    ]
    stamps = [path.stat().st_mtime_ns for path in (header, tcl, vivado)]
    assert gen.main(args) == 0
    assert [path.stat().st_mtime_ns for path in (header, tcl, vivado)] == stamps


def test_main_writes_the_overlay_json(gen, tmp_path: Path, default_config_path: Path) -> None:
    """``seizure_accel.json``, which ``make bitstream`` writes beside the overlay for the
    driver (Task 9.2): the header's values and the config's hash."""
    out = tmp_path / "seizure_accel.json"
    args = ["--config", str(default_config_path), "--out", str(tmp_path / "accel_params.h")]
    assert gen.main([*args, "--overlay-json", str(out)]) == 0
    record = json.loads(out.read_text("utf-8"))
    cfg = load_config(default_config_path)
    assert record["config_sha256"] == config_hash(cfg)
    assert record["generated_by"] == "hw/scripts/gen_params.py" and record["variant"] == "v1"
    assert record["ARCH_ID"] == 1 and record["HW_VERSION"] == HW_VERSION
    assert record["MAX_CH"] == 8 and record["BLOB_MAX_WORDS"] == blob_words(1, 8)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("hw.mac_parallel=12", "multiple of PAR"),
        ("hw.max_channels=4", "largest channel count"),
    ],
)
def test_refuses_shapes_the_hls_code_cannot_build(
    gen, default_config_path: Path, override: str, message: str
) -> None:
    cfg = load_config(default_config_path, [override])
    with pytest.raises(gen.ParamsError, match=message):
        gen.params(cfg)
