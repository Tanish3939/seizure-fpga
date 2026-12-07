"""Command-line entry point used by the Makefile (SPEC.md, Phase 0 task 6).

Every sub-command takes ``--config PATH`` and any number of ``--set key=value``
overrides, and validates the config before doing anything. Sub-commands whose phase
has not landed yet exit with status 3, so a ``make`` target can never pass a gate by
accident.

    seizure config --config configs/experiments/ch8.yaml   # print the resolved config
    seizure train --set train.epochs_fp32=5                 # once Phase 4 lands
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable, Sequence

from seizure.config import Config, ConfigError, config_hash, dump_config, load_config

DEFAULT_CONFIG = "configs/default.yaml"
EXIT_BAD_CONFIG = 2
EXIT_NOT_IMPLEMENTED = 3

Handler = Callable[[Config, argparse.Namespace], int]

#: Sub-commands still to be built: name -> (phase that builds it, help text).
STUBS: dict[str, tuple[int, str]] = {
    "download": (1, "mirror CHB-MIT from PhysioNet with SHA-256 checks and resume"),
    "build-data": (1, "build timelines, raw caches, window tables and folds"),
    "baseline": (2, "train and evaluate the band-power baseline"),
    "filter-golden": (3, "build filter coefficients and the filtered int16 cache"),
    "train": (4, "train FP32 CNNs per patient with leave-one-seizure-out"),
    "quant": (5, "run QAT, export INT8 profiles and write the quantisation report"),
    "vectors": (5, "write golden test vectors for HLS and the board"),
    "personalize": (6, "build base and per-patient profiles"),
    "report": (10, "regenerate every report from results files"),
    "external-test": (10, "run the one-time Siena external test (R7)"),
}


def _cmd_config(cfg: Config, args: argparse.Namespace) -> int:
    sys.stdout.write(dump_config(cfg))
    sys.stdout.write(f"# sha256: {config_hash(cfg)}\n")
    return 0


def _stub(name: str, phase: int) -> Handler:
    def handler(cfg: Config, args: argparse.Namespace) -> int:
        print(
            f"seizure {name}: not implemented yet; Phase {phase} builds it "
            "(see SPEC.md and docs/progress.md).",
            file=sys.stderr,
        )
        return EXIT_NOT_IMPLEMENTED

    return handler


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        metavar="PATH",
        help=f"config file or experiment file (default: {DEFAULT_CONFIG})",
    )
    common.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override one config key, e.g. labels.sop_min=15 (repeatable)",
    )
    parser = argparse.ArgumentParser(
        prog="seizure",
        description="FPGA seizure-prediction research demonstrator, not a medical device.",
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    config_cmd = sub.add_parser(
        "config", parents=[common], help="print the resolved config and its SHA-256"
    )
    config_cmd.set_defaults(handler=_cmd_config)
    for name, (phase, text) in STUBS.items():
        stub_cmd = sub.add_parser(name, parents=[common], help=f"{text} [Phase {phase}]")
        stub_cmd.set_defaults(handler=_stub(name, phase))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        cfg = load_config(args.config, args.overrides)
    except ConfigError as exc:
        print(f"seizure {args.command}: {exc}", file=sys.stderr)
        return EXIT_BAD_CONFIG
    return args.handler(cfg, args)


if __name__ == "__main__":
    sys.exit(main())
