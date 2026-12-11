"""``make deploy`` (SPEC.md, Task 9.1): the manifest ``seizure deploy-manifest`` writes,
and ``hw/scripts/deploy.sh`` against stand-in ``ssh``, ``rsync`` and ``scp`` that log
their arguments."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from seizure import deploy
from seizure.cli import EXIT_FAILED, main
from seizure.config import config_hash, config_to_dict, load_config
from seizure.deploy import CPU_BASELINE_FILES, OVERLAY_FILES, DeployError, write_manifest

HOST = "192.168.2.99"
TARGET = f"xilinx@{HOST}"
DEST = "/home/xilinx/seizure"
SSH = "-o BatchMode=yes -o ConnectTimeout=10"


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """What a repository deploys: board/, the overlay, the C baseline and two vector sets."""
    root = tmp_path / "repo"
    (root / "board" / "driver").mkdir(parents=True)
    (root / "board" / "driver" / "seizure_accel.py").write_text("# driver\n")
    build = root / "hw" / "build"
    build.mkdir(parents=True)
    for name in OVERLAY_FILES:
        (build / name).write_bytes(name.encode())
    for name in CPU_BASELINE_FILES:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(f"/* {name} */\n")
    for name in ("sample", "chb06"):
        d = root / "vectors" / name
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"name": name}))
    return root


@pytest.fixture
def stream(tmp_path: Path) -> Path:
    d = tmp_path / "streams"
    d.mkdir()
    (d / "chb06_fold0.npy").write_bytes(b"samples")
    (d / "chb06_fold0.bin").write_bytes(b"profile")
    (d / "chb06_fold0.json").write_text(json.dumps({"samples": {"sha256": "ab" * 32}}))
    return d / "chb06_fold0.npy"


@pytest.fixture
def cfg(default_config_path: Path):  # noqa: ANN201
    return load_config(default_config_path)


def _manifest(path: Path) -> tuple[str, dict[str, str]]:
    """The manifest's target line, and its items as remote path -> local path."""
    header, *lines = path.read_text(encoding="utf-8").splitlines()
    items = {}
    for line in lines:
        local, remote = line.split("\t")
        items[remote] = local
    return header, items


def test_manifest_lists_everything_with_its_remote_path(
    cfg, tree: Path, stream: Path, tmp_path: Path
) -> None:
    out = tmp_path / "deploy"
    profile = tmp_path / "chb06_fold1.bin"
    profile.write_bytes(b"another profile")
    record = write_manifest(cfg, out, board=HOST, streams=[stream], profiles=[profile], root=tree)
    header, items = _manifest(out / "manifest.tsv")
    assert header == f"# target\t{TARGET}\t{DEST}"
    build = tree / "hw" / "build"
    assert items == {
        "board": str((tree / "board").resolve()),
        **{f"overlay/{n}": str((build / n).resolve()) for n in OVERLAY_FILES},
        **{n: str((tree / n).resolve()) for n in CPU_BASELINE_FILES},
        "vectors/chb06": str((tree / "vectors" / "chb06").resolve()),
        "vectors/sample": str((tree / "vectors" / "sample").resolve()),
        **{
            f"streams/chb06_fold0{s}": str(stream.with_suffix(s).resolve())
            for s in (".npy", ".json", ".bin")
        },
        "profiles/chb06_fold1.bin": str(profile.resolve()),
        "deploy_info.json": str((out / "deploy_info.json").resolve()),
    }
    info = json.loads((out / "deploy_info.json").read_text())
    assert info == record
    assert info["config_sha256"] == config_hash(cfg) and info["seed"] == cfg.seed
    assert info["target"] == TARGET and info["deploy_dir"] == DEST
    assert set(info["overlay"]) == set(OVERLAY_FILES)
    assert set(info["cpu_baseline"]) == set(CPU_BASELINE_FILES)
    assert info["config"] == config_to_dict(cfg)  # the board reads settings here (R11)
    assert [s["name"] for s in info["vector_sets"]] == ["chb06", "sample"]
    assert info["streams"] == [{"stem": "chb06_fold0", "samples_sha256": "ab" * 32}]
    assert info["profiles"][0]["file"] == "chb06_fold1.bin"


def test_manifest_defaults_to_the_config_board(cfg, tree: Path, tmp_path: Path) -> None:
    write_manifest(cfg, tmp_path / "deploy", streams=[], root=tree)
    header, _ = _manifest(tmp_path / "deploy" / "manifest.tsv")
    assert header == f"# target\t{cfg.board.user}@{cfg.board.host}\t{DEST}"


def test_manifest_refuses(cfg, tree: Path, stream: Path, tmp_path: Path) -> None:
    out = tmp_path / "deploy"
    with pytest.raises(DeployError, match="letters, digits"):
        write_manifest(cfg, out, board="pynq; reboot", streams=[], root=tree)
    with pytest.raises(DeployError, match="not a vector set"):
        write_manifest(cfg, out, vector_sets=[tree / "board"], streams=[], root=tree)
    stream.with_suffix(".bin").unlink()
    with pytest.raises(DeployError, match="lacks"):
        write_manifest(cfg, out, streams=[stream], root=tree)
    (tree / "cpu_baseline" / "cnn_int.c").unlink()
    with pytest.raises(DeployError, match="no C baseline"):
        write_manifest(cfg, out, streams=[], root=tree)
    (tree / "hw" / "build" / "seizure_accel.json").unlink()
    with pytest.raises(DeployError, match="no overlay"):
        write_manifest(cfg, out, streams=[], root=tree)
    assert not (out / "manifest.tsv").exists()


def test_cli_says_what_is_missing(
    default_config_path: Path,
    tree: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(deploy, "REPO_ROOT", tree)
    args = ["deploy-manifest", "--config", str(default_config_path), "--board", HOST]
    args += ["--out", str(tmp_path / "deploy"), "--vectors", str(tree / "vectors" / "sample")]
    (tree / "hw" / "build" / "seizure_accel.bit").unlink()
    assert main([*args, "--stream", str(tmp_path / "none.npy")]) == EXIT_FAILED
    assert "make bitstream" in capsys.readouterr().err


# ---------------------------------------------------------------------- deploy.sh

FAKE = """#!/bin/bash
printf '%s\\n' "{tool} $*" >> "$FAKE_LOG"
case "$*" in
  *"command -v rsync") [[ -z ${{NO_REMOTE_RSYNC:-}} ]] ;;
  *" true") [[ -z ${{NO_KEY:-}} ]] || exit 255 ;;
esac
"""


@pytest.fixture
def shell(tmp_path: Path, repo_root: Path):  # noqa: ANN201
    """Runs deploy.sh with stand-in ssh, rsync and scp first on PATH; returns the log."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("ssh", "rsync", "scp"):
        path = bin_dir / tool
        path.write_text(FAKE.format(tool=tool))
        path.chmod(0o755)
    log = tmp_path / "calls.log"

    def run(*args: str, **env: str) -> tuple[subprocess.CompletedProcess[str], list[str]]:
        log.write_text("")
        environ = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
        environ.update(FAKE_LOG=str(log), **env)
        script = repo_root / "hw" / "scripts" / "deploy.sh"
        done = subprocess.run(
            ["bash", str(script), *args], capture_output=True, text=True, env=environ, check=False
        )
        return done, log.read_text().splitlines()

    return run


@pytest.fixture
def manifest(cfg, tree: Path, tmp_path: Path) -> Path:
    write_manifest(cfg, tmp_path / "deploy", board=HOST, streams=[], root=tree)
    return tmp_path / "deploy" / "manifest.tsv"


def test_push_uses_rsync_and_replaces_folders(shell, manifest: Path, tree: Path) -> None:
    done, calls = shell("push", str(manifest))
    assert done.returncode == 0, done.stderr
    assert calls[0] == f"ssh {SSH} {TARGET} true"  # the key login, before anything else
    assert calls[1].startswith(f"ssh {SSH} {TARGET} mkdir -p ")
    made = set(calls[1].split("mkdir -p ")[1].split())
    assert made == {
        f"{DEST}/.",
        f"{DEST}/overlay",
        f"{DEST}/cpu_baseline",
        f"{DEST}/hw/hls/include",
        f"{DEST}/vectors",
    }
    assert calls[2] == f"ssh {SSH} {TARGET} command -v rsync"
    board = tree / "board"
    assert (
        f"rsync -a --delete --exclude=__pycache__ --exclude=.DS_Store --exclude=*.pyc "
        f"-e ssh {SSH} {board.resolve()}/ {TARGET}:{DEST}/board/"
    ) in calls
    bit = (tree / "hw" / "build" / "seizure_accel.bit").resolve()
    assert f"rsync -a -e ssh {SSH} {bit} {TARGET}:{DEST}/overlay/seizure_accel.bit" in calls
    header = (tree / "hw" / "hls" / "include" / "accel_params.h").resolve()
    assert f"rsync -a -e ssh {SSH} {header} {TARGET}:{DEST}/hw/hls/include/accel_params.h" in calls
    # board, 3 overlay files, 3 C baseline files, 2 sets, deploy_info.json
    assert len([c for c in calls if c.startswith("rsync")]) == 10
    assert "with rsync" in done.stderr


def test_push_falls_back_to_scp(shell, manifest: Path, tree: Path) -> None:
    done, calls = shell("push", str(manifest), NO_REMOTE_RSYNC="1")
    assert done.returncode == 0, done.stderr
    assert not [c for c in calls if c.startswith("rsync")]
    board = (tree / "board").resolve()
    assert f"scp -rp {SSH} {board} {TARGET}:{DEST}/./" in calls
    sample = (tree / "vectors" / "sample").resolve()
    assert f"scp -rp {SSH} {sample} {TARGET}:{DEST}/vectors/" in calls
    bit = (tree / "hw" / "build" / "seizure_accel.bit").resolve()
    assert f"scp -p {SSH} {bit} {TARGET}:{DEST}/overlay/seizure_accel.bit" in calls
    assert "with scp" in done.stderr


def test_push_without_a_key_login_stops_first(shell, manifest: Path) -> None:
    done, calls = shell("push", str(manifest), NO_KEY="1")
    assert done.returncode == 2
    assert calls == [f"ssh {SSH} {TARGET} true"]
    assert f"ssh-copy-id {TARGET}" in done.stderr


def test_dry_run_prints_and_runs_nothing(shell, manifest: Path) -> None:
    done, calls = shell("push", "-n", str(manifest))
    assert done.returncode == 0, done.stderr
    assert calls == []
    printed = done.stdout.splitlines()
    assert printed[0].startswith("ssh -o BatchMode=yes")
    assert sum(line.startswith("rsync -a") for line in printed) == 10


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("# target\tme@host;reboot\t/home/xilinx/seizure", "bad target"),
        ("# target\txilinx@pynq\trelative/dir", "bad deploy folder"),
        ("target\txilinx@pynq\t/home/xilinx/seizure", "does not start with"),
    ],
)
def test_push_refuses_a_bad_header(shell, manifest: Path, line: str, message: str) -> None:
    rest = manifest.read_text().splitlines()[1:]
    manifest.write_text("\n".join([line, *rest]) + "\n")
    done, calls = shell("push", str(manifest))
    assert done.returncode == 2 and message in done.stderr and calls == []


def test_push_refuses_an_unsafe_remote_path(shell, manifest: Path) -> None:
    text = manifest.read_text().replace("\toverlay/seizure_accel.bit", "\t../escape.bit")
    manifest.write_text(text)
    done, calls = shell("push", str(manifest))
    assert done.returncode == 2 and "bad remote path" in done.stderr and calls == []


def test_pull_copies_the_results_folder(shell, tmp_path: Path) -> None:
    local = tmp_path / "results" / "board"
    done, calls = shell("pull", TARGET, f"{DEST}/results/board", str(local))
    assert done.returncode == 0, done.stderr
    assert local.is_dir()
    assert calls[-1] == f"rsync -a -e ssh {SSH} {TARGET}:{DEST}/results/board/ {local}/"
    done, calls = shell("pull", TARGET, f"{DEST}/results/board", str(local), NO_REMOTE_RSYNC="1")
    assert calls[-1] == f"scp -rp {SSH} {TARGET}:{DEST}/results/board/* {local}/"


def test_make_deploy_refreshes_the_copies_then_pushes(repo_root: Path) -> None:
    # Run as a top-level make. Under `make test` the environment holds MAKELEVEL and
    # MAKEFLAGS, and GNU make 4 (CI's Ubuntu) then prints "Entering/Leaving directory"
    # lines around the commands; macOS's make 3.81 does not.
    parent = {"MAKEFLAGS", "MFLAGS", "MAKELEVEL"}
    environ = {k: v for k, v in os.environ.items() if k not in parent}
    done = subprocess.run(
        [
            "make",
            "--no-print-directory",
            "-n",
            "deploy",
            f"BOARD={HOST}",
            "VECTOR_SETS=vectors/sample",
        ],
        cwd=repo_root,
        env=environ,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    joined = done.stdout.replace("\\\n", " ")  # make prints continued lines as written
    lines = [line for line in joined.splitlines() if line.strip()]
    assert lines[0].startswith("cp src/seizure/golden/arch.py") and "board/_golden/" in lines[0]
    manifest = next(line for line in lines if "deploy-manifest" in line)
    assert f"--board {HOST}" in manifest and "--vectors vectors/sample" in manifest
    assert lines[-1] == "bash hw/scripts/deploy.sh push hw/build/deploy/manifest.tsv"
