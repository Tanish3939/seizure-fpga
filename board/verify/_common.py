"""What the verification scripts share: provenance, hashes and result files.

Every results file records where it came from (R12): the overlay and its parameters, and
``deploy_info.json``, which ``make deploy`` writes into the deploy folder with the git
commit, the config's SHA-256 and seed, and what it copied. Standard library and NumPy
only (R11).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

DEPLOY_INFO = "deploy_info.json"
DEFAULT_OVERLAY = "overlay/seizure_accel.bit"
DEFAULT_OUT = "results/board"


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def provenance(
    overlay: str | Path, params: dict[str, Any], deploy_info: str | Path
) -> dict[str, Any]:
    """The overlay, its parameters' config hash, and the deploy record (R12)."""
    try:
        deployed = json.loads(Path(deploy_info).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        deployed = None
    return {
        "overlay": {
            "bitfile": str(overlay),
            "sha256": sha256_file(overlay),
            "config_sha256": params.get("config_sha256"),
            "arch_id": params.get("ARCH_ID"),
        },
        "deploy": deployed,
        "git_commit": None if deployed is None else deployed.get("git_commit"),
        "config_sha256": None if deployed is None else deployed.get("config_sha256"),
        "seed": None if deployed is None else deployed.get("seed"),
        "host": platform.node(),
        "numpy": np.__version__,
        "generated_utc": utc_now(),
    }


def write_json(path: str | Path, record: dict[str, Any]) -> None:
    """Write ``record`` atomically, so a crash never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=1)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class Tally:
    """Exact-match counts per check, and each check's first mismatch."""

    def __init__(self) -> None:
        self.checks: dict[str, dict[str, Any]] = {}

    def compare(self, check: str, window: int, tensor: str, expected: Any, actual: Any) -> bool:
        record = self.checks.setdefault(check, {"compared": 0, "exact": 0, "first_mismatch": None})
        record["compared"] += 1
        e = np.asarray(expected).reshape(-1)
        a = np.asarray(actual).reshape(-1)
        if e.shape == a.shape and np.array_equal(e, a):
            record["exact"] += 1
            return True
        if record["first_mismatch"] is None:
            if e.shape != a.shape:
                detail: dict[str, Any] = {"expected_size": int(e.size), "actual_size": int(a.size)}
            else:
                index = int(np.flatnonzero(e != a)[0])
                detail = {"index": index, "expected": int(e[index]), "actual": int(a[index])}
            record["first_mismatch"] = {"window": window, "tensor": tensor, **detail}
        return False

    def fail(self, check: str, window: int, message: str) -> None:
        """A call that raised instead of answering."""
        record = self.checks.setdefault(check, {"compared": 0, "exact": 0, "first_mismatch": None})
        record["compared"] += 1
        if record["first_mismatch"] is None:
            record["first_mismatch"] = {"window": window, "error": message}

    def expect(self, check: str, ok: bool, detail: str) -> bool:
        """A yes-or-no check (the negative and swap tests)."""
        record = self.checks.setdefault(check, {"compared": 0, "exact": 0, "first_mismatch": None})
        record["compared"] += 1
        if ok:
            record["exact"] += 1
        elif record["first_mismatch"] is None:
            record["first_mismatch"] = {"detail": detail}
        return bool(ok)

    @property
    def passed(self) -> bool:
        return all(r["compared"] == r["exact"] for r in self.checks.values())
