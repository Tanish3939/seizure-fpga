"""Write the HLS parameter header from the config (SPEC.md, Task 7.1).

``hw/hls/include/accel_params.h`` fixes the accelerator's compile-time shape:

- ``ARCH_ID`` (the variant, H4), ``MAX_CH``, ``WIN``, ``PAR`` (MACs per cycle),
  ``HW_VERSION`` (H1), ``SETTLE_SAMPLES`` (``filter.settle_s`` at ``data.fs``) and
  ``BLOB_MAX_WORDS`` (the blob of this variant at ``MAX_CH`` channels);
- for each layer ``Lx_CIN, Lx_COUT, Lx_K, Lx_S, Lx_D, Lx_PAD, Lx_POOL, Lx_LIN, Lx_LOUT``
  (N5, N9), where ``LOUT`` is the convolution's length before pooling and the next
  layer's ``LIN`` is ``LOUT // POOL``. Layer 1 is sized for ``MAX_CH`` input channels;
  a profile with fewer uses part of it;
- the filter format (N3), the head (N6) and the activation buffers (H5), which the HLS
  types and loops are written against.

Every value comes from the config or from the contract tables in
:mod:`seizure.golden.arch` and :mod:`seizure.golden.blob`, so the header cannot drift
from the golden model. ``--tcl`` also writes the part and clock period for
``hw/hls/run_hls.tcl``, and ``--vivado-tcl`` the part, board, clock and implementation
strategy for ``hw/vivado/*.tcl`` (Phase 8). ``--overlay-json`` writes every value of the
header as JSON, with the variant and the config's SHA-256: ``make bitstream`` puts it
next to the overlay as ``seizure_accel.json``, from which the board's driver learns the
``ARCH_ID`` and layer shapes the overlay was built with (Phase 9, Task 9.2).

Usage::

    uv run python hw/scripts/gen_params.py --config configs/default.yaml \\
        --out hw/hls/include/accel_params.h --tcl hw/build/hls_params.tcl \\
        --vivado-tcl hw/build/vivado_params.tcl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from seizure.config import Config, config_hash, load_config
from seizure.golden.arch import (
    ALLOWED_N_CHANNELS,
    ARCH_IDS,
    HEAD_CHANNELS,
    HEAD_LENGTH,
    HEAD_SHIFT,
    HW_VERSION,
    N_CLASSES,
    arch_layers,
    conv_out_len,
)
from seizure.golden.blob import blob_words

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "hw" / "hls" / "include" / "accel_params.h"

#: Bytes in each activation ping-pong buffer (H5, Task 7.6).
ACT_BYTES = 4096
#: Width of the filter's products and sums (N3: at least 72 bits).
FPROD_BITS = 72
#: The keys of each layer, in the order the header lists them (Task 7.1).
LAYER_KEYS = ("CIN", "COUT", "K", "S", "D", "PAD", "POOL", "LIN", "LOUT")


class ParamsError(ValueError):
    """The config describes a shape the accelerator cannot be built for."""


def params(cfg: Config) -> dict[str, int]:
    """Every ``#define`` of the header, by name."""
    arch_id = ARCH_IDS[cfg.model.variant]
    max_ch = cfg.hw.max_channels
    win = cfg.hw.window_samples
    par = cfg.hw.mac_parallel
    out: dict[str, int] = {
        "ARCH_ID": arch_id,
        "MAX_CH": max_ch,
        "WIN": win,
        "PAR": par,
        "HW_VERSION": HW_VERSION,
        "SETTLE_SAMPLES": cfg.settle_samples,
        "BLOB_MAX_WORDS": blob_words(arch_id, max_ch),
    }
    cin, length = max_ch, win
    for i, layer in enumerate(arch_layers(arch_id), start=1):
        lout = conv_out_len(length, layer)
        values = (cin, layer.out, layer.k, layer.stride, layer.dilation, layer.pad, layer.pool)
        values += (length, lout)
        out.update({f"L{i}_{key}": v for key, v in zip(LAYER_KEYS, values, strict=True)})
        cin, length = layer.out, lout // layer.pool
    out.update(
        {
            "HEAD_CH": HEAD_CHANNELS,
            "HEAD_LEN": HEAD_LENGTH,
            "HEAD_SHIFT": HEAD_SHIFT,
            "N_CLASSES": N_CLASSES,
            "COEF_FRAC": cfg.filter.coef_frac_bits,
            "COEF_BITS": cfg.filter.coef_frac_bits + 2,
            "STATE_FRAC": cfg.filter.state_frac_bits,
            "STATE_BITS": cfg.filter.state_bits,
            "FPROD_BITS": FPROD_BITS,
            "ACT_BYTES": ACT_BYTES,
            "BANK_DEPTH": ACT_BYTES // par,
        }
    )
    _check(out)
    return out


def _check(p: dict[str, int]) -> None:
    """Refuse shapes the HLS code is not written for."""
    problems = []
    if max(ALLOWED_N_CHANNELS) > p["MAX_CH"]:
        problems.append(f"MAX_CH {p['MAX_CH']} is below the largest channel count")
    if p["PAR"] < 1 or p["WIN"] % p["PAR"] or p["ACT_BYTES"] % p["PAR"]:
        problems.append(f"PAR {p['PAR']} must divide WIN {p['WIN']} and {p['ACT_BYTES']}")
    if p["MAX_CH"] * p["WIN"] > p["ACT_BYTES"]:
        problems.append("the x8 window does not fit an activation buffer (H5)")
    for i in (1, 2, 3):
        cout, lout = p[f"L{i}_COUT"], p[f"L{i}_LOUT"]
        if cout % p["PAR"]:
            problems.append(f"layer {i} has {cout} outputs, not a multiple of PAR {p['PAR']}")
        elif cout // p["PAR"] * lout > p["BANK_DEPTH"]:
            problems.append(f"layer {i}'s output does not fit an activation buffer (H5)")
    if p["L3_COUT"] != p["HEAD_CH"] or p["L3_LOUT"] // p["L3_POOL"] != p["HEAD_LEN"]:
        problems.append("conv3 must end with HEAD_CH channels of HEAD_LEN samples (N6)")
    if p["COEF_BITS"] + p["STATE_BITS"] + 2 > p["FPROD_BITS"]:
        problems.append("the filter's products do not fit FPROD_BITS (N3)")
    if problems:
        raise ParamsError("; ".join(problems))


def render(cfg: Config, source: str) -> str:
    """The header's text."""
    p = params(cfg)
    lines = [
        f"/* Generated by hw/scripts/gen_params.py from {source} (variant {cfg.model.variant},",
        f"   config SHA-256 {config_hash(cfg)[:12]}); do not edit. SPEC.md, Task 7.1. */",
        "#ifndef ACCEL_PARAMS_H",
        "#define ACCEL_PARAMS_H",
        "",
    ]
    for name, value in p.items():
        if name == "L1_CIN":
            lines.append("")
        text = f"0x{value:08X}" if name == "HW_VERSION" else str(value)
        lines.append(f"#define {name} {text}")
        if name == "L3_LOUT":
            lines.append("")
    lines += ["", "#endif /* ACCEL_PARAMS_H */", ""]
    return "\n".join(lines)


def render_tcl(cfg: Config) -> str:
    """Part and clock for ``run_hls.tcl``: ``hw.part`` and ``hw.clock_mhz``."""
    period = 1000.0 / cfg.hw.clock_mhz
    return (
        "# Generated by hw/scripts/gen_params.py; do not edit.\n"
        f"set HLS_PART {cfg.hw.part}\n"
        f"set HLS_CLOCK_NS {period:g}\n"
    )


def render_vivado_tcl(cfg: Config) -> str:
    """Part, board, FCLK_CLK0 and implementation strategy for ``hw/vivado/build_bd.tcl`` and
    ``build_bitstream.tcl``: ``hw.part``, ``hw.board``, ``hw.clock_mhz`` (the accelerator's
    clock, so the PS's FCLK_CLK0) and ``hw.impl_strategy``."""
    return (
        "# Generated by hw/scripts/gen_params.py; do not edit.\n"
        f"set VIVADO_PART {cfg.hw.part}\n"
        f"set VIVADO_BOARD {cfg.hw.board}\n"
        f"set VIVADO_FCLK_MHZ {cfg.hw.clock_mhz:g}\n"
        f"set VIVADO_IMPL_STRATEGY {{{cfg.hw.impl_strategy}}}\n"
    )


def render_overlay_json(cfg: Config) -> str:
    """The header's values as JSON, for the overlay's ``seizure_accel.json`` (Task 9.2)."""
    record: dict[str, object] = {
        "generated_by": "hw/scripts/gen_params.py",
        "variant": cfg.model.variant,
        "config_sha256": config_hash(cfg),
    }
    record.update(params(cfg))
    return json.dumps(record, indent=1) + "\n"


def _write_if_changed(path: Path, text: str) -> bool:
    """Write ``text`` unless the file already holds it, so make sees no change; whether
    it wrote."""
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--tcl", type=Path, default=None)
    ap.add_argument("--vivado-tcl", type=Path, default=None)
    ap.add_argument("--overlay-json", type=Path, default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    try:
        header = render(cfg, str(args.config))
    except ParamsError as exc:
        print(f"gen_params: {exc}", file=sys.stderr)
        return 1
    outputs = [(args.out, header)]
    if args.tcl is not None:
        outputs.append((args.tcl, render_tcl(cfg)))
    if args.vivado_tcl is not None:
        outputs.append((args.vivado_tcl, render_vivado_tcl(cfg)))
    if args.overlay_json is not None:
        outputs.append((args.overlay_json, render_overlay_json(cfg)))
    for path, text in outputs:
        state = "wrote" if _write_if_changed(path, text) else "unchanged"
        print(f"gen_params: {state} {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
