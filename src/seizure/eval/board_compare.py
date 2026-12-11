"""The board's results against the host's (SPEC.md, Task 9.5): ``seizure board-compare``.

1. With ``--board``, pulls ``<deploy_dir>/results/`` from the board into ``<results>/``
   with ``hw/scripts/deploy.sh pull`` (SSH keys only): ``results/board/`` and, from Phase
   10, ``results/board_bench.csv``. The pull adds and updates files, never deletes.
2. Vector sets: every ``verify_<set>.json`` must report every comparison exact (Task 9.3).
3. Streams: for every ``stream_<stem>.json`` and ``.npz`` from the board, with the stream's
   export record (``<processed>/streams/<stem>.json``):

   - the board was given the exported samples and profile (their SHA-256s), and
     replayed every window;
   - the accelerator's and the ARM golden model's scores are identical on every window;
   - on the fold's test windows, the board's scores equal Phase 5's golden scores
     (``scores.npz``), the host golden results;
   - the fold evaluated again on the board's scores, with Phase 5's threshold and Phase
     5's own code (:func:`seizure.eval.metrics.evaluate_test`), gives exactly Phase 5's
     alarm times and event metrics (``metrics.json``), and the alarm times the board
     computed itself are the same.

Writes ``<results>/board/board_compare.json``. It also says which included patients have
a full, exact stream: the acceptance needs one per included patient, or the first three
when time is short, logged in ``docs/decisions.md``. Exit status 0 only if at least one
vector set and one stream were compared and every check holds.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from seizure.config import Config
from seizure.data.build import provenance
from seizure.data.splits import load_folds, rows_from_ranges
from seizure.data.stream_export import streams_dir
from seizure.data.timeline import Timeline
from seizure.data.windows import load_windows
from seizure.eval.metrics import evaluate_test, plan_fold
from seizure.eval.report import json_safe, write_results

__all__ = ["BoardCompareError", "board_results_dir", "compare_stream", "pull", "run_compare"]

REPO_ROOT = Path(__file__).resolve().parents[3]
DEPLOY_SH = REPO_ROOT / "hw" / "scripts" / "deploy.sh"
RESULTS_SUBDIR = "board"


class BoardCompareError(RuntimeError):
    """Inputs are missing or cannot be read."""


def board_results_dir(cfg: Config) -> Path:
    return Path(cfg.paths.results) / RESULTS_SUBDIR


def pull(cfg: Config, board: str, local: Path) -> None:
    """Copy the board's ``results/`` folder into ``local`` (``<results>``)."""
    target = f"{cfg.board.user}@{board}"
    remote = f"{cfg.board.deploy_dir.rstrip('/')}/results"
    done = subprocess.run(["bash", str(DEPLOY_SH), "pull", target, remote, str(local)], check=False)
    if done.returncode != 0:
        raise BoardCompareError(f"pulling {target}:{remote} failed (exit {done.returncode})")


def _check(checks: list[dict[str, Any]], name: str, ok: bool, detail: str) -> bool:
    checks.append({"check": name, "ok": bool(ok), "detail": detail})
    return bool(ok)


def compare_stream(cfg: Config, summary_path: Path, export_dir: Path) -> dict[str, Any]:
    """Every check of one replayed stream."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    stem = str(summary["stream"])
    meta = json.loads((export_dir / f"{stem}.json").read_text(encoding="utf-8"))
    if summary.get("aborted"):  # the board stopped answering: nothing to compare
        detail = f"aborted: {summary['aborted']}"
        return {
            "stream": stem,
            "case": str(meta["case"]),
            "fold": meta["fold"],
            "passed": False,
            "checks": [{"check": "replay", "ok": False, "detail": detail}],
        }
    with np.load(summary_path.with_suffix(".npz"), allow_pickle=False) as saved:
        board = saved["board_scores"].astype(np.int64)
        arm = saved["golden_scores"].astype(np.int64)
        scored = saved["scored"].astype(bool)
        board_alarms = saved["alarm_times_board"]
    checks: list[dict[str, Any]] = []
    _check(
        checks,
        "inputs",
        summary["samples_sha256"] == meta["samples"]["sha256"]
        and summary["profile_sha256"] == meta["profile"]["sha256"],
        "the board replayed the exported samples and profile",
    )
    full = bool(summary["full"]) and board.size == int(meta["windows"])
    _check(checks, "full stream", full, f"{board.size} of {meta['windows']} windows replayed")
    differ = np.flatnonzero(board != arm)
    _check(
        checks,
        "board = ARM golden",
        board.shape == arm.shape and differ.size == 0,
        f"{differ.size} of {board.size} windows differ"
        + (f"; first at window {int(differ[0])}" if differ.size else ""),
    )
    case = str(meta["case"])
    interim = Path(cfg.paths.interim) / case
    processed = Path(cfg.paths.processed) / case
    _, eval_stream = load_windows(processed / "windows.npz")
    blocks, folds, _ = load_folds(processed / "folds.json")
    fold = next(f for f in folds if f.name == meta["fold"])
    test_rows = rows_from_ranges(fold.test_stream_rows)
    host = json.loads(Path(meta["host"]["metrics"]).read_text(encoding="utf-8"))
    expected = host["evaluations"][0]
    with np.load(meta["host"]["scores"], allow_pickle=False) as saved:
        stream_rows = saved["stream_rows"].astype(np.int64)
        golden = saved["golden_scores"].astype(np.int64)
    order = np.argsort(stream_rows, kind="stable")
    found = np.searchsorted(stream_rows, test_rows, sorter=order)
    pos = order[np.minimum(found, max(order.size - 1, 0))] if order.size else found
    aligned = _check(
        checks,
        "test windows",
        full
        and int(scored.sum()) == test_rows.size
        and order.size > 0
        and np.array_equal(stream_rows[pos], test_rows),
        f"{int(scored.sum())} scored windows on the board, {test_rows.size} in the fold, "
        "every one in Phase 5's scores",
    )
    if not aligned:  # the board's scores cannot be lined up with the host's
        return {
            "stream": stem,
            "case": case,
            "fold": meta["fold"],
            "passed": False,
            "checks": checks,
        }
    on_test = board[scored]
    host_scores = golden[pos]
    mismatch = np.flatnonzero(on_test != host_scores)
    _check(
        checks,
        "board = host golden",
        mismatch.size == 0,
        f"{mismatch.size} of {test_rows.size} test windows differ from Phase 5's golden scores",
    )
    onsets = [z.onset_s for z in Timeline.load(interim / "timeline.json").seizures]
    plan = plan_fold(case, fold, eval_stream, blocks, onsets, cfg)
    scores = np.zeros(eval_stream.size, dtype=np.float64)
    scores[test_rows] = on_test
    again = json_safe(
        evaluate_test(
            scores,
            eval_stream,
            test_rows,
            cfg,
            threshold=float(expected["threshold"]),
            case=case,
            fold=fold.name,
            scheme=fold.scheme,
            test_block=fold.test_block,
            test_onset_s=plan.test_onset_s,
            all_onsets=plan.all_onsets,
            threshold_source=str(expected["threshold_source"]),
            threshold_interictal_h=float(expected["threshold_interictal_h"]),
            threshold_false_alarms=int(expected["threshold_false_alarms"]),
            val_interictal_h=float(expected["val_interictal_h"]),
        ).to_dict()
    )
    differing = sorted(k for k in expected if again.get(k) != expected[k])
    _check(
        checks,
        "events = host",
        not differing,
        "alarm times and event metrics equal Phase 5's"
        if not differing
        else f"differ in {differing}",
    )
    _check(
        checks,
        "board alarms = host",
        [float(t) for t in board_alarms] == [float(t) for t in expected["alarm_times"]],
        f"board {[float(t) for t in board_alarms]}, host {expected['alarm_times']}",
    )
    return {
        "stream": stem,
        "case": case,
        "fold": meta["fold"],
        "windows": int(board.size),
        "test_windows": int(test_rows.size),
        "alarm_times": expected["alarm_times"],
        "events": {k: again[k] for k in ("n_seizures", "n_predicted", "false_alarms", "fpr_per_h")},
        "passed": all(c["ok"] for c in checks),
        "checks": checks,
    }


def run_compare(
    cfg: Config, board: str | None, results: Path | None, export_dir: Path | None
) -> dict[str, Any]:
    """Pull (with ``board``), compare everything, write ``board_compare.json``."""
    local = board_results_dir(cfg) if results is None else results
    if board:
        everything = Path(cfg.paths.results)
        everything.mkdir(parents=True, exist_ok=True)
        pull(cfg, board, everything)
    exports = streams_dir(cfg) if export_dir is None else export_dir
    vectors = []
    for path in sorted(local.glob("verify_*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        exact = sum(c["exact"] for c in record["checks"].values())
        total = sum(c["compared"] for c in record["checks"].values())
        vectors.append(
            {
                "set": record["set"],
                "exact": exact,
                "compared": total,
                "passed": bool(record["passed"]),
            }
        )
    streams = []
    for path in sorted(local.glob("stream_*.json")):
        try:
            streams.append(compare_stream(cfg, path, exports))
        except (OSError, KeyError, ValueError, StopIteration) as exc:
            raise BoardCompareError(f"{path}: {exc}") from exc
    try:
        listed = json.loads((Path(cfg.paths.processed) / "cases.json").read_text("utf-8"))
        included = list(listed["included"])
    except (OSError, KeyError, ValueError):
        included = []
    covered = sorted({s["case"] for s in streams if s["passed"]})
    record = {
        "vector_sets": vectors,
        "streams": streams,
        "included_patients": included,
        "patients_with_exact_stream": covered,
        "patients_missing": [c for c in included if c not in covered],
        "passed": bool(vectors)
        and bool(streams)
        and all(v["passed"] for v in vectors)
        and all(s["passed"] for s in streams),
        **provenance(cfg),
    }
    write_results(local / "board_compare.json", record)
    return record
