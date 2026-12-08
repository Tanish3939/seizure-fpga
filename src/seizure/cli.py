"""Command-line entry point used by the Makefile (SPEC.md, Phase 0 task 6).

Every sub-command takes ``--config PATH`` and any number of ``--set key=value``
overrides, and validates the config before doing anything. Sub-commands whose phase
has not landed yet exit with status 3, so a ``make`` target can never pass a gate by
accident.

    seizure config --config configs/experiments/ch8.yaml   # print the resolved config
    seizure download --cases chb01,chb02                    # partial mirror for development
    seizure build-data --jobs 4                             # timelines, windows, folds, report
    seizure baseline --cases chb01,chb03                    # band-power baseline and report
    seizure train --set train.epochs_fp32=5                 # once Phase 4 lands
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from seizure.config import Config, ConfigError, config_hash, dump_config, load_config

DEFAULT_CONFIG = "configs/default.yaml"
EXIT_FAILED = 1
EXIT_BAD_CONFIG = 2
EXIT_NOT_IMPLEMENTED = 3
DEFAULT_JOBS = 4

Handler = Callable[[Config, argparse.Namespace], int]

#: Sub-commands still to be built: name -> (phase that builds it, help text).
STUBS: dict[str, tuple[int, str]] = {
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


def _case_list(text: str) -> tuple[str, ...]:
    """Parse ``--cases chb01,chb02``."""
    cases = tuple(part.strip() for part in text.split(",") if part.strip())
    if not cases or any(not re.fullmatch(r"chb\d{2}", case) for case in cases):
        raise argparse.ArgumentTypeError(f"expected a list like chb01,chb02, got {text!r}")
    return cases


def _positive_int(text: str) -> int:
    """Parse ``--jobs N``."""
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a positive whole number, got {text!r}")
    return value


def _selected_cases(cfg: Config, args: argparse.Namespace) -> tuple[str, ...] | None:
    """Cases from ``--cases``, else from ``data.cases``; ``None`` means all of them."""
    if args.cases:
        return args.cases
    return None if cfg.data.cases == "all" else tuple(cfg.data.cases)


def _cmd_download(cfg: Config, args: argparse.Namespace) -> int:
    from seizure.data.download import CHBMIT_URL, DownloadError, mirror

    if cfg.data.dataset != "chbmit":
        print(
            "seizure download: only CHB-MIT is mirrored here; Siena comes in Phase 10.",
            file=sys.stderr,
        )
        return EXIT_BAD_CONFIG
    dest = Path(cfg.paths.raw_chbmit)
    try:
        result = mirror(CHBMIT_URL, dest, _selected_cases(cfg, args), jobs=args.jobs)
    except DownloadError as exc:
        print(f"seizure download: {exc}", file=sys.stderr)
        return EXIT_FAILED
    print(
        f"{dest}: {result.files} files verified against SHA256SUMS.txt "
        f"({result.downloaded} downloaded, {result.bytes_fetched / 1e9:.2f} GB; "
        f"{result.already_verified + result.rehashed_ok} already complete)"
    )
    return 0


def _cmd_build_data(cfg: Config, args: argparse.Namespace) -> int:
    from seizure.data.build import BuildError, build_all

    try:
        results = build_all(
            cfg, _selected_cases(cfg, args), jobs=args.jobs, report_path=Path(args.report)
        )
    except BuildError as exc:
        print(f"seizure build-data: {exc}", file=sys.stderr)
        return EXIT_FAILED
    included = [r.case for r in results if r.included]
    folds = sum(r.n_folds for r in results)
    print(
        f"{len(results)} cases built; {len(included)} included ({', '.join(included) or 'none'}); "
        f"leakage check passed on {folds} folds; report: {args.report}"
    )
    return 0


def _cmd_baseline(cfg: Config, args: argparse.Namespace) -> int:
    from seizure.train.baseline import BaselineError, run_baseline

    try:
        results = run_baseline(
            cfg, _selected_cases(cfg, args), jobs=args.jobs, report_path=Path(args.report)
        )
    except BaselineError as exc:
        print(f"seizure baseline: {exc}", file=sys.stderr)
        return EXIT_FAILED
    loso = results["summary"].get("loso")
    if loso is not None:
        print(
            f"{loso['n_patients']} patients; LOSO: {loso['n_significant']} above chance, "
            f"median sensitivity {loso['median_sensitivity']:.2f}, "
            f"median FPR/h {loso['median_fpr_per_h']:.2f}, median TiW {loso['median_tiw']:.1%}"
        )
    check = results["calibration"]
    shares = ", ".join(
        f"{scheme} {check[scheme]['fraction']:.1%}"
        for scheme in ("loso", "chronological")
        if scheme in check
    )
    print(
        f"random-score check ({check['repeats']} repeats): {shares} called above chance; "
        f"{'passed' if check['passed'] else 'FAILED'}; report: {args.report}"
    )
    if not check["passed"]:
        print(
            "seizure baseline: the random-score check failed: random scores are called above "
            "chance too often (Task 2.6)",
            file=sys.stderr,
        )
        return EXIT_FAILED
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

    jobs = argparse.ArgumentParser(add_help=False)
    jobs.add_argument(
        "--cases",
        type=_case_list,
        default=None,
        metavar="chb01,chb02",
        help="only these cases (default: data.cases from the config)",
    )
    jobs.add_argument(
        "--jobs",
        type=_positive_int,
        default=DEFAULT_JOBS,
        metavar="N",
        help=f"work on N files or cases at a time (default {DEFAULT_JOBS})",
    )
    download_cmd = sub.add_parser(
        "download",
        parents=[common, jobs],
        help="mirror CHB-MIT from PhysioNet with SHA-256 checks and resume [Phase 1]",
    )
    download_cmd.set_defaults(handler=_cmd_download)
    build_cmd = sub.add_parser(
        "build-data",
        parents=[common, jobs],
        help="build timelines, raw caches, window tables, folds and the Phase 1 report [Phase 1]",
    )
    build_cmd.add_argument(
        "--report",
        default="reports/phase1_data.md",
        metavar="PATH",
        help="where to write the Phase 1 report (default: reports/phase1_data.md)",
    )
    build_cmd.set_defaults(handler=_cmd_build_data)
    baseline_cmd = sub.add_parser(
        "baseline",
        parents=[common, jobs],
        help="train and evaluate the band-power baseline, with the random-score check [Phase 2]",
    )
    baseline_cmd.add_argument(
        "--report",
        default="reports/phase2_baseline.md",
        metavar="PATH",
        help="where to write the Phase 2 report (default: reports/phase2_baseline.md)",
    )
    baseline_cmd.set_defaults(handler=_cmd_baseline)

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
