"""Command-line entry point used by the Makefile (SPEC.md, Phase 0 task 6).

Every sub-command takes ``--config PATH`` and any number of ``--set key=value``
overrides, and validates the config before doing anything. Sub-commands whose phase
has not landed yet exit with status 3, so a ``make`` target can never pass a gate by
accident.

    seizure config --config configs/experiments/ch8.yaml   # print the resolved config
    seizure download --cases chb01,chb02                    # partial mirror for development
    seizure build-data --jobs 4                             # timelines, windows, folds, report
    seizure baseline --cases chb01,chb03                    # band-power baseline and report
    seizure filter-golden --jobs 4                          # filter coefficients and cache
    seizure train --jobs 8 --set train.epochs_fp32=5        # FP32 CNNs, every fold
    seizure train-report --run configs/default.yaml ...     # variant choice, Phase 4 report
    seizure quant --jobs 4                                  # INT8 and INT4 QAT, profiles, report
    seizure vectors                                         # golden test vectors
    seizure personalize --jobs 8                            # Phase 6 stages, profiles, report
    seizure export-stream --cases chb06 --fold 0            # a test stream for the board
    seizure deploy-manifest --board 192.168.2.99            # what make deploy copies
    seizure board-compare --board 192.168.2.99              # the board's results vs the host's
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
#: ``train-report`` chose a variant but docs/decisions.md at HEAD does not record it yet.
EXIT_NOT_PREREGISTERED = 4
DEFAULT_JOBS = 4
#: The four runs of Task 4.4: v0, v1 and v2 on 4 channels, v1 on 8 channels.
DEFAULT_TRAIN_RUNS = (
    "configs/experiments/model_v0.yaml",
    "configs/default.yaml",
    "configs/experiments/model_v2.yaml",
    "configs/experiments/ch8.yaml",
)

Handler = Callable[[Config, argparse.Namespace], int]

#: Sub-commands still to be built: name -> (phase that builds it, help text). Phase 10
#: built the last one; a stub added later exits with EXIT_NOT_IMPLEMENTED.
STUBS: dict[str, tuple[int, str]] = {}


def _cmd_config(cfg: Config, args: argparse.Namespace) -> int:
    sys.stdout.write(dump_config(cfg))
    sys.stdout.write(f"# sha256: {config_hash(cfg)}\n")
    return 0


def _case_list(text: str) -> tuple[str, ...]:
    """Parse ``--cases chb01,chb02`` (Siena's patients are ``PN01``, ``PN03``, ...)."""
    cases = tuple(part.strip() for part in text.split(",") if part.strip())
    if not cases or any(not re.fullmatch(r"chb\d{2}|PN\d{2}", case) for case in cases):
        raise argparse.ArgumentTypeError(
            f"expected a list like chb01,chb02 (or PN01,PN03 for Siena), got {text!r}"
        )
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
    from seizure.data import download

    # data.dataset picks the release: CHB-MIT (Task 1.1), or Siena for Task 10.4 with
    # --set data.dataset=siena (make siena-data).
    if cfg.data.dataset == "siena":
        url, dest = download.SIENA_URL, Path(cfg.paths.raw_siena)
    else:
        url, dest = download.CHBMIT_URL, Path(cfg.paths.raw_chbmit)
    try:
        result = download.mirror(url, dest, _selected_cases(cfg, args), jobs=args.jobs)
    except download.DownloadError as exc:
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


def _cmd_filter_golden(cfg: Config, args: argparse.Namespace) -> int:
    from seizure.data.filtered import FilterError, run_filter_golden

    try:
        results = run_filter_golden(
            cfg, _selected_cases(cfg, args), jobs=args.jobs, report_path=Path(args.report)
        )
    except FilterError as exc:
        print(f"seizure filter-golden: {exc}", file=sys.stderr)
        return EXIT_FAILED
    snr = results["snr"]
    cases = results["cases"]
    shifts = sorted({fold["input_shift"] for case in cases.values() for fold in case["folds"]})
    print(
        f"{len(cases)} cases filtered into the int16 cache; input shifts {shifts}; "
        f"SNR {snr['snr_db']:.1f} dB (target {snr['min_db']:g}): "
        f"{'passed' if snr['passed'] else 'FAILED'}; report: {args.report}"
    )
    if not snr["passed"]:
        print(
            "seizure filter-golden: the fixed-point filter's SNR against float64 is below "
            f"{snr['min_db']:g} dB (Task 3.3)",
            file=sys.stderr,
        )
        return EXIT_FAILED
    return 0


def _cmd_train(cfg: Config, args: argparse.Namespace) -> int:
    from seizure.train.train_fp32 import TrainError, run_dir, run_train

    try:
        results = run_train(cfg, _selected_cases(cfg, args), jobs=args.jobs)
    except TrainError as exc:
        print(f"seizure train: {exc}", file=sys.stderr)
        return EXIT_FAILED
    v = results["validation"]
    print(
        f"{cfg.model.variant} on {cfg.n_channels} channels: {v['n_folds']} folds trained in "
        f"{len(results['cases'])} cases, {len(results['skipped'])} skipped; mean validation "
        f"window AUC {v['mean_auc']:.4f}; results: {run_dir(cfg) / 'results.json'}"
    )
    return 0


def _cmd_train_report(cfg: Config, args: argparse.Namespace) -> int:
    from seizure.train.fp32_report import (
        DIGEST_CHARS,
        ReportError,
        decision_entry,
        run_train_report,
    )

    runs = args.runs or list(DEFAULT_TRAIN_RUNS)
    try:
        written, selection = run_train_report(
            cfg, runs, args.overrides, report_path=Path(args.report)
        )
    except ReportError as exc:
        print(f"seizure train-report: {exc}", file=sys.stderr)
        return EXIT_FAILED
    for entry in selection["runs"]:
        mark = "  <- chosen" if entry["run"] == selection["chosen"] else ""
        print(
            f"{entry['run']:<16} {entry['n_folds']:>3} folds  mean validation AUC "
            f"{entry['mean_val_auc']:.4f}{mark}"
        )
    if not written:
        print(
            "\nThe choice must be recorded before any test table is written (Task 4.4). Add "
            "this to docs/decisions.md, commit it, then run this command again:\n\n"
            + decision_entry(selection)
        )
        print(
            f"seizure train-report: docs/decisions.md at HEAD does not quote selection sha256 "
            f"{selection['sha256'][:DIGEST_CHARS]} yet",
            file=sys.stderr,
        )
        return EXIT_NOT_PREREGISTERED
    print(f"chosen: {selection['chosen']}; report: {args.report}")
    return 0


def _cmd_quant(cfg: Config, args: argparse.Namespace) -> int:
    from seizure.train.quant_report import run_quant_report
    from seizure.train.train_qat import QuantError, run_quant

    try:
        int8, int4 = run_quant(cfg, _selected_cases(cfg, args), jobs=args.jobs)
        run_quant_report(cfg, Path(args.report))
    except QuantError as exc:
        print(f"seizure quant: {exc}", file=sys.stderr)
        return EXIT_FAILED
    a = int8["agreement"]
    agree = a["window_decisions_agree"] / a["test_windows"] if a["test_windows"] else float("nan")
    print(
        f"{cfg.model.variant} on {cfg.n_channels} channels: {len(int8['exports'])} INT8 "
        f"profiles; mean validation window AUC INT8 {int8['validation']['mean_auc']:.4f}, "
        f"INT4 {int4['validation']['mean_auc']:.4f}; Brevitas and golden agree on "
        f"{100 * agree:.2f}% of window decisions; report: {args.report}"
    )
    return 0


def _cmd_personalize(cfg: Config, args: argparse.Namespace) -> int:
    from seizure.personalize.pipeline import PersonalizeError, run_personalize
    from seizure.personalize.report import run_personalize_report

    try:
        results = run_personalize(cfg, _selected_cases(cfg, args), jobs=args.jobs)
        run_personalize_report(cfg, Path(args.report))
    except PersonalizeError as exc:
        print(f"seizure personalize: {exc}", file=sys.stderr)
        return EXIT_FAILED
    curve = ", ".join(f"{stage} {s['median_ioc']:+.3f}" for stage, s in results["summary"].items())
    n = sum(1 for row in results["patients"].values() for cell in row.values() if "result" in cell)
    print(
        f"{len(results['cases'])} patients, {n} profiles; median IoC by stage: {curve}; "
        f"report: {args.report}"
    )
    return 0


def _cmd_vectors(cfg: Config, args: argparse.Namespace) -> int:
    from seizure.data.vectors import VectorsError, run_vectors

    try:
        record = run_vectors(cfg)
    except VectorsError as exc:
        print(f"seizure vectors: {exc}", file=sys.stderr)
        return EXIT_FAILED
    sets = record["sets"]
    print(
        f"{len(sets)} vector sets ({', '.join(m['name'] for m in sets)}), "
        f"{sum(m['windows'] for m in sets)} windows, in {record['vectors_dir']}/; "
        f"sha256 over every file {record['digest_sha256']}"
    )
    return 0


def _cmd_export_stream(cfg: Config, args: argparse.Namespace) -> int:
    from seizure.data.stream_export import ExportError, run_export

    try:
        metas = run_export(cfg, args.cases, args.fold, args.out)
    except (ExportError, OSError, KeyError, ValueError) as exc:
        print(f"seizure export-stream: {exc}", file=sys.stderr)
        return EXIT_FAILED
    for m in metas:
        scored = sum(b - a for a, b in m["scored"])
        print(
            f"{m['case']} {m['fold']}: {m['windows']} windows ({scored} scored), "
            f"profile {m['profile']['profile_id']}, {m['samples']['file']}"
        )
    return 0


def _cmd_deploy_manifest(cfg: Config, args: argparse.Namespace) -> int:
    from seizure.deploy import DeployError, write_manifest

    try:
        record = write_manifest(
            cfg,
            Path(args.out),
            board=args.board,
            vector_sets=args.vectors or None,
            streams=args.stream or None,
            profiles=args.profile,
        )
    except (DeployError, OSError, KeyError, ValueError) as exc:
        print(f"seizure deploy-manifest: {exc}", file=sys.stderr)
        return EXIT_FAILED
    print(
        f"{record['target']}:{record['deploy_dir']}: overlay, board/, "
        f"{len(record['vector_sets'])} vector set(s), {len(record['streams'])} stream(s), "
        f"{len(record['profiles'])} extra profile(s); manifest in {args.out}"
    )
    return 0


def _cmd_board_compare(cfg: Config, args: argparse.Namespace) -> int:
    from seizure.eval.board_compare import BoardCompareError, run_compare

    try:
        record = run_compare(cfg, args.board, args.results, args.streams)
    except (BoardCompareError, OSError, KeyError, ValueError) as exc:
        print(f"seizure board-compare: {exc}", file=sys.stderr)
        return EXIT_FAILED
    for v in record["vector_sets"]:
        print(f"vectors {v['set']}: {v['exact']}/{v['compared']} exact")
    for s in record["streams"]:
        failed = [c["check"] for c in s["checks"] if not c["ok"]]
        print(f"stream {s['stream']}: {'exact' if s['passed'] else 'FAILED: ' + ', '.join(failed)}")
    print(
        f"patients with an exact stream: {record['patients_with_exact_stream'] or 'none'}; "
        f"missing: {record['patients_missing'] or 'none'}; "
        f"{'PASS' if record['passed'] else 'FAIL'}"
    )
    return 0 if record["passed"] else EXIT_FAILED


def _cmd_bench_host(cfg: Config, args: argparse.Namespace) -> int:
    from seizure.bench_host import run_bench_host

    record = run_bench_host(cfg, windows=args.windows, warmup=args.warmup)
    for run in record["runs"]:
        cpu = run["cpu_us"]
        print(
            f"FP32, {run['n_channels']} channels ({run['model']}): CPU time per window "
            f"median {cpu['median']:.1f} µs, p95 {cpu['p95']:.1f} µs, p99 {cpu['p99']:.1f} µs"
        )
    print(f"on {record['machine']['cpu']}, the development PC, not the board")
    return 0


def _cmd_external_test(cfg: Config, args: argparse.Namespace) -> int:
    from seizure.external import ExternalError, check_frozen, run_external_test

    try:
        frozen = check_frozen()
        results = run_external_test(cfg, frozen_commit=frozen)
    except ExternalError as exc:
        print(f"seizure external-test: {exc}", file=sys.stderr)
        return EXIT_FAILED
    print(
        f"Siena: {len(results['patients']) + len(results['dropped'])} patients, "
        f"{len(results['dropped'])} dropped, {len(results['included'])} included, "
        f"{len(results['results'])} evaluated"
    )
    for stage, found in results["summary"].items():
        if found:
            print(
                f"  {stage}: {found['n_significant']} of {found['n_patients']} patients above "
                f"chance at p < {found['alpha']:g}"
            )
    return 0


def _cmd_report(cfg: Config, args: argparse.Namespace) -> int:
    from seizure.energy import EnergyError
    from seizure.final_report import ReportError, regenerate_phase_reports, run_final_report

    try:
        project = load_config(args.project_config)
        done = run_final_report(cfg, project, args.out, config_name=args.config)
    except (ReportError, EnergyError) as exc:
        print(f"seizure report: {exc}", file=sys.stderr)
        return EXIT_FAILED
    print(
        f"wrote {done['report']} and its trace: {done['numbers']} numbers from "
        f"{len(done['files'])} results files"
    )
    for name, status in regenerate_phase_reports(cfg, project, args.out.parent).items():
        print(f"  {name}: {status}")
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
    filter_cmd = sub.add_parser(
        "filter-golden",
        parents=[common, jobs],
        help="build filter coefficients, the filtered int16 cache and input shifts [Phase 3]",
    )
    filter_cmd.add_argument(
        "--report",
        default="reports/phase3_filter.md",
        metavar="PATH",
        help="where to write the Phase 3 report (default: reports/phase3_filter.md)",
    )
    filter_cmd.set_defaults(handler=_cmd_filter_golden)
    train_cmd = sub.add_parser(
        "train",
        parents=[common, jobs],
        help="train FP32 CNNs on every fold of the configured variant [Phase 4]",
    )
    train_cmd.set_defaults(handler=_cmd_train)
    report_cmd = sub.add_parser(
        "train-report",
        parents=[common],
        help="choose the variant on validation data, then write the Phase 4 report [Phase 4]",
    )
    report_cmd.add_argument(
        "--run",
        dest="runs",
        action="append",
        default=[],
        metavar="CONFIG",
        help="config of one training run (repeatable; default: the four runs of Task 4.4)",
    )
    report_cmd.add_argument(
        "--report",
        default="reports/phase4_fp32.md",
        metavar="PATH",
        help="where to write the Phase 4 report (default: reports/phase4_fp32.md)",
    )
    report_cmd.set_defaults(handler=_cmd_train_report)
    quant_cmd = sub.add_parser(
        "quant",
        parents=[common, jobs],
        help="run INT8 and INT4 QAT, export INT8 profiles, write the quantisation report [Phase 5]",
    )
    quant_cmd.add_argument(
        "--report",
        default="reports/phase5_quant.md",
        metavar="PATH",
        help="where to write the Phase 5 report (default: reports/phase5_quant.md)",
    )
    quant_cmd.set_defaults(handler=_cmd_quant)
    personalize_cmd = sub.add_parser(
        "personalize",
        parents=[common, jobs],
        help="build the base and per-patient profiles of every stage, write the report [Phase 6]",
    )
    personalize_cmd.add_argument(
        "--report",
        default="reports/phase6_personalization.md",
        metavar="PATH",
        help="where to write the Phase 6 report (default: reports/phase6_personalization.md)",
    )
    personalize_cmd.set_defaults(handler=_cmd_personalize)
    vectors_cmd = sub.add_parser(
        "vectors",
        parents=[common],
        help="write golden test vectors for HLS and the board [Phase 5]",
    )
    vectors_cmd.set_defaults(handler=_cmd_vectors)
    export_cmd = sub.add_parser(
        "export-stream",
        parents=[common],
        help="write one fold's test stream, raw samples and profile, for the board [Phase 9]",
    )
    export_cmd.add_argument(
        "--cases",
        type=_case_list,
        default=None,
        help="comma-separated (default: every included case)",
    )
    export_cmd.add_argument(
        "--fold", type=int, default=None, help="Phase 5 fold index (default: each case's first)"
    )
    export_cmd.add_argument(
        "--out", type=Path, default=None, help="output folder (default: <processed>/streams)"
    )
    export_cmd.set_defaults(handler=_cmd_export_stream)
    manifest_cmd = sub.add_parser(
        "deploy-manifest",
        parents=[common],
        help="list what make deploy copies to the board, and write deploy_info.json [Phase 9]",
    )
    manifest_cmd.add_argument("--board", default=None, help="address (default: board.host)")
    manifest_cmd.add_argument("--out", default="hw/build/deploy", help="(default: hw/build/deploy)")
    manifest_cmd.add_argument(
        "--vectors", action="append", type=Path, default=[], help="a vector set (default: all)"
    )
    manifest_cmd.add_argument(
        "--stream", action="append", type=Path, default=[], help="a stream's .npy (default: all)"
    )
    manifest_cmd.add_argument(
        "--profile", action="append", type=Path, default=[], help="an extra profile blob"
    )
    manifest_cmd.set_defaults(handler=_cmd_deploy_manifest)
    compare_cmd = sub.add_parser(
        "board-compare",
        parents=[common],
        help="pull the board's results and check them against the host's exactly [Phase 9]",
    )
    compare_cmd.add_argument(
        "--board", default=None, help="pull from this address first (default: no pull)"
    )
    compare_cmd.add_argument(
        "--results", type=Path, default=None, help="board results (default: <results>/board)"
    )
    compare_cmd.add_argument(
        "--streams", type=Path, default=None, help="exported streams (default: <processed>/streams)"
    )
    compare_cmd.set_defaults(handler=_cmd_board_compare)
    bench_cmd = sub.add_parser(
        "bench-host",
        parents=[common],
        help="time the FP32 model per window on this PC, for reference [Phase 10]",
    )
    bench_cmd.add_argument("--windows", type=int, default=1000, help="timed windows (default 1000)")
    bench_cmd.add_argument("--warmup", type=int, default=50, help="warm-up windows (default 50)")
    bench_cmd.set_defaults(handler=_cmd_bench_host)

    external_cmd = sub.add_parser(
        "external-test",
        parents=[common],
        help="run the one Siena external test, from the commit tagged frozen-v1 (R7) [Phase 10]",
    )
    external_cmd.set_defaults(handler=_cmd_external_test)

    report_cmd = sub.add_parser(
        "report",
        parents=[common],
        help="write reports/final_report.md from the results files; --config is the chosen "
        "run's [Phase 10]",
    )
    report_cmd.add_argument(
        "--project-config",
        default=DEFAULT_CONFIG,
        help="config whose results folder holds the baseline, the variant choice and the "
        f"hardware runs (default: {DEFAULT_CONFIG})",
    )
    report_cmd.add_argument(
        "--out", type=Path, default=Path("reports/final_report.md"), help="the report's path"
    )
    report_cmd.set_defaults(handler=_cmd_report)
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
