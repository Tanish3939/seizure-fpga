"""What ``make deploy`` copies to the board (SPEC.md, Task 9.1): ``seizure deploy-manifest``.

``make deploy BOARD=<ip>`` refreshes ``board/_golden/`` (``make board-golden``), then
this module writes two files into ``hw/build/deploy/``, and ``hw/scripts/deploy.sh push``
copies what they list to ``<board.user>@<BOARD>:<board.deploy_dir>/`` over SSH, with
``rsync`` where both ends have it and ``scp`` otherwise, logging in with SSH keys only:

- ``manifest.tsv``: a ``# target`` line (``user@host`` and the deploy folder), then one
  line per item, ``<local path><TAB><remote path>``, the remote path relative to the
  deploy folder. Items: ``board/`` as ``board``; the overlay's ``.bit``, ``.hwh`` and
  ``.json`` into ``overlay/``; the C baseline's source and Makefile into
  ``cpu_baseline/`` and the header it includes into ``hw/hls/include/`` (Task 10.1; the
  board builds it, so no binary from here is copied); each vector set into ``vectors/``;
  each stream's three files into ``streams/``; each extra profile into ``profiles/``;
  ``deploy_info.json``.
- ``deploy_info.json``: the git commit, config hash and seed (R12), the resolved config
  (the board's scripts read settings such as ``data.eval_hop_s`` there, having no YAML
  reader, R11), the target, and the SHA-256 of everything copied, which the board's
  results files quote.

By default every local vector set (``vectors/*/meta.json``) and every exported stream
(``<processed>/streams/*.npy``) goes; profiles go only when named, since each vector set
and stream carries its own.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from seizure.config import Config, config_to_dict
from seizure.data.build import provenance
from seizure.data.stream_export import streams_dir

__all__ = ["OVERLAY_FILES", "DeployError", "write_manifest"]

REPO_ROOT = Path(__file__).resolve().parents[2]
OVERLAY_FILES = ("seizure_accel.bit", "seizure_accel.hwh", "seizure_accel.json")
#: The C baseline (Task 10.1), as sources: ``make -C cpu_baseline test`` builds it there.
CPU_BASELINE_FILES = (
    "cpu_baseline/cnn_int.c",
    "cpu_baseline/Makefile",
    "hw/hls/include/accel_params.h",
)
STREAM_SUFFIXES = (".npy", ".json", ".bin")
#: Remote paths are written into shell commands: keep them plain.
SAFE_PATH = re.compile(r"[A-Za-z0-9._/-]+")


class DeployError(RuntimeError):
    """Something ``make deploy`` must copy is missing or unsafe."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe(text: str, what: str) -> str:
    if not SAFE_PATH.fullmatch(text) or ".." in text.split("/"):
        raise DeployError(f"{what} {text!r} must use only letters, digits and . _ / -")
    return text


def write_manifest(
    cfg: Config,
    out_dir: Path,
    *,
    board: str | None = None,
    vector_sets: Sequence[Path] | None = None,
    streams: Sequence[Path] | None = None,
    profiles: Sequence[Path] = (),
    root: Path | None = None,
) -> dict[str, Any]:
    """Write ``manifest.tsv`` and ``deploy_info.json``; returns the deploy record.

    ``root`` is the repository (default: this one): ``board/``, ``hw/build/`` and
    ``vectors/`` are found under it."""
    root = REPO_ROOT if root is None else Path(root)
    host = _safe(board or cfg.board.host, "the board address")
    user = _safe(cfg.board.user, "board.user")
    dest = _safe(cfg.board.deploy_dir.rstrip("/"), "board.deploy_dir")
    if not dest.startswith("/"):
        raise DeployError(f"board.deploy_dir must be an absolute path, got {dest!r}")
    entries: list[tuple[Path, str]] = [(root / "board", "board")]
    overlay = [root / "hw" / "build" / name for name in OVERLAY_FILES]
    missing = [str(p) for p in overlay if not p.is_file()]
    if missing:
        raise DeployError(f"no overlay: {', '.join(missing)}; make bitstream writes them (Phase 8)")
    entries += [(p, f"overlay/{p.name}") for p in overlay]
    baseline = [root / name for name in CPU_BASELINE_FILES]
    missing = [str(p) for p in baseline if not p.is_file()]
    if missing:
        raise DeployError(f"no C baseline: {', '.join(missing)}")
    entries += [(p, name) for p, name in zip(baseline, CPU_BASELINE_FILES, strict=True)]
    if vector_sets is None:
        vector_sets = sorted(p.parent for p in (root / "vectors").glob("*/meta.json"))
    sets = []
    for d in vector_sets:
        d = Path(d)
        meta = d / "meta.json"
        if not meta.is_file():
            raise DeployError(f"{d} is not a vector set (no meta.json)")
        entries.append((d, f"vectors/{_safe(d.name, 'a vector set name')}"))
        sets.append({"name": d.name, "meta_sha256": _sha256(meta)})
    if streams is None:
        streams = sorted(streams_dir(cfg).glob("*.npy"))
    sent_streams = []
    for s in streams:
        stem = Path(s).with_suffix("")
        files = [stem.with_suffix(suffix) for suffix in STREAM_SUFFIXES]
        absent = [str(f) for f in files if not f.is_file()]
        if absent:
            raise DeployError(f"stream {stem.name} lacks {', '.join(absent)}")
        for f in files:
            entries.append((f, f"streams/{_safe(f.name, 'a stream file')}"))
        meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
        sent_streams.append({"stem": stem.name, "samples_sha256": meta["samples"]["sha256"]})
    sent_profiles = []
    for p in profiles:
        p = Path(p)
        if not p.is_file():
            raise DeployError(f"no profile {p}")
        entries.append((p, f"profiles/{_safe(p.name, 'a profile name')}"))
        sent_profiles.append({"file": p.name, "sha256": _sha256(p)})
    out_dir.mkdir(parents=True, exist_ok=True)
    info = out_dir / "deploy_info.json"
    record = {
        **provenance(cfg),
        "config": config_to_dict(cfg),
        "target": f"{user}@{host}",
        "deploy_dir": dest,
        "overlay": {p.name: _sha256(p) for p in overlay},
        "cpu_baseline": {
            name: _sha256(p) for p, name in zip(baseline, CPU_BASELINE_FILES, strict=True)
        },
        "vector_sets": sets,
        "streams": sent_streams,
        "profiles": sent_profiles,
    }
    info.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    entries.append((info, "deploy_info.json"))
    lines = [f"# target\t{user}@{host}\t{dest}"]
    for local, remote in entries:
        if "\t" in str(local) or "\n" in str(local):
            raise DeployError(f"a local path holds a tab or newline: {local!r}")
        lines.append(f"{local.resolve()}\t{remote}")
    (out_dir / "manifest.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return record
