"""Tests for seizure.data.download against a local HTTP mirror (SPEC.md, Task 1.1)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from seizure.data.download import (
    DownloadError,
    case_of,
    mirror,
    parse_sha256sums,
    select_files,
    unverified_files,
)

DIGEST_A = "a" * 64
DIGEST_B = "b" * 64


def _populate(root: Path) -> dict[str, bytes]:
    """A tiny release: two cases plus top-level files, as on PhysioNet."""
    files = {
        "RECORDS": b"chb01/chb01_01.edf\nchb02/chb02_01.edf\n",
        "chb01/chb01-summary.txt": b"Data Sampling Rate: 256 Hz\n",
        "chb01/chb01_01.edf": bytes(range(256)) * 40,
        "chb01/chb01_02.edf": b"\x01\x02" * 3000,
        "chb02/chb02_01.edf": b"second case" * 500,
        "chb02/chb02_01.edf.seizures": b"\x00\x01",
    }
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return files


@pytest.fixture
def release(http_mirror):
    files = _populate(http_mirror.root)
    http_mirror.write_sums()
    return http_mirror, files


def _mirror(url: str, dest: Path, cases=None, **kwargs):
    kwargs.setdefault("backoff_s", 0.0)
    kwargs.setdefault("timeout_s", 10.0)
    return mirror(url, dest, cases, **kwargs)


# -- SHA256SUMS.txt -----------------------------------------------------------------


def test_parse_sha256sums_formats() -> None:
    text = (
        f"{DIGEST_A} RECORDS\n"  # PhysioNet's single space
        f"{DIGEST_B}  chb01/chb01_01.edf\n"  # sha256sum's two spaces
        f"{DIGEST_A.upper()} *chb01/chb01_02.edf\n"  # binary mode, upper-case hex
        f"{DIGEST_B} ./chb02/chb02_01.edf\n"
        "\n"
        f"{DIGEST_A} RECORDS\n"  # the same entry twice
    )
    assert parse_sha256sums(text) == {
        "RECORDS": DIGEST_A,
        "chb01/chb01_01.edf": DIGEST_B,
        "chb01/chb01_02.edf": DIGEST_A,
        "chb02/chb02_01.edf": DIGEST_B,
    }


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "lists no files"),
        ("not a checksum line\n", "line 1"),
        (f"{DIGEST_A} RECORDS\n{DIGEST_B} RECORDS\n", "different digests"),
        (f"{DIGEST_A} ../etc/passwd\n", "unsafe path"),
        (f"{DIGEST_A} /abs/path\n", "unsafe path"),
        (f"{DIGEST_A} chb01/../../x\n", "unsafe path"),
        (f"{'a' * 63} RECORDS\n", "line 1"),
    ],
)
def test_parse_sha256sums_rejects(text: str, message: str) -> None:
    with pytest.raises(DownloadError, match=message):
        parse_sha256sums(text)


@pytest.mark.parametrize(
    ("path", "case"),
    [
        ("chb01/chb01_03.edf", "chb01"),
        ("chb17/chb17a_03.edf", "chb17"),
        ("RECORDS", None),
        ("shoeb-icml-2010.pdf", None),
        ("chb1/x.edf", None),
        ("chb01", None),
    ],
)
def test_case_of(path: str, case: str | None) -> None:
    assert case_of(path) == case


def test_select_files() -> None:
    sums = {"RECORDS": DIGEST_A, "chb01/a.edf": DIGEST_A, "chb02/b.edf": DIGEST_B}
    assert select_files(sums, None) == sums
    assert select_files(sums, ["chb02"]) == {"RECORDS": DIGEST_A, "chb02/b.edf": DIGEST_B}
    with pytest.raises(DownloadError, match="unknown case.*chb03"):
        select_files(sums, ["chb02", "chb03"])


# -- mirroring ------------------------------------------------------------------------


def test_mirror_downloads_and_verifies_everything(release, tmp_path: Path) -> None:
    server, files = release
    dest = tmp_path / "raw"
    result = _mirror(server.url, dest, jobs=3)
    assert result.files == len(files)
    assert result.downloaded == len(files)
    sums_size = (server.root / "SHA256SUMS.txt").stat().st_size
    assert result.bytes_fetched == sum(len(b) for b in files.values()) + sums_size
    for rel, data in files.items():
        assert (dest / rel).read_bytes() == data
    assert not list(dest.rglob("*.part"))
    assert unverified_files(dest) == []


def test_rerun_is_a_noop_without_network(release, tmp_path: Path) -> None:
    server, _ = release
    dest = tmp_path / "raw"
    _mirror(server.url, dest)
    before = len(server.requests)
    again = _mirror(server.url, dest)
    assert again.was_noop and again.downloaded == 0 and again.bytes_fetched == 0
    assert len(server.requests) == before
    # Nothing listens on port 9: a complete mirror still needs no network at all.
    offline = _mirror("http://127.0.0.1:9/", dest, retries=0)
    assert offline.was_noop


def test_cases_flag_downloads_only_those_cases(release, tmp_path: Path) -> None:
    server, _ = release
    dest = tmp_path / "raw"
    result = _mirror(server.url, dest, cases=["chb02"])
    assert result.files == 3  # RECORDS and the two chb02 files; chb01 is skipped
    assert (dest / "chb02" / "chb02_01.edf").is_file()
    assert (dest / "RECORDS").is_file()
    assert not (dest / "chb01").exists()
    assert unverified_files(dest, ["chb02"]) == []
    assert "chb01/chb01_01.edf" in unverified_files(dest)


def test_resumes_a_partial_download(release, tmp_path: Path) -> None:
    server, files = release
    dest = tmp_path / "raw"
    rel = "chb01/chb01_01.edf"
    part = dest / (rel + ".part")
    part.parent.mkdir(parents=True)
    part.write_bytes(files[rel][:4000])
    _mirror(server.url, dest, cases=["chb01"])
    assert server.served(rel) == ["bytes=4000-"]
    assert (dest / rel).read_bytes() == files[rel]
    assert not part.exists()


def test_complete_partial_file_is_verified_not_refetched(release, tmp_path: Path) -> None:
    server, files = release
    dest = tmp_path / "raw"
    rel = "chb01/chb01_02.edf"
    part = dest / (rel + ".part")
    part.parent.mkdir(parents=True)
    part.write_bytes(files[rel])
    _mirror(server.url, dest, cases=["chb01"])
    assert server.served(rel) == [f"bytes={len(files[rel])}-"]  # answered 416
    assert (dest / rel).read_bytes() == files[rel]


def test_corrupt_partial_file_restarts_from_scratch(release, tmp_path: Path) -> None:
    server, files = release
    dest = tmp_path / "raw"
    rel = "chb01/chb01_01.edf"
    part = dest / (rel + ".part")
    part.parent.mkdir(parents=True)
    part.write_bytes(b"\xff" * 1000)  # wrong bytes: the resumed file cannot match
    _mirror(server.url, dest, cases=["chb01"])
    assert server.served(rel) == ["bytes=1000-", None]
    assert (dest / rel).read_bytes() == files[rel]


def test_server_that_ignores_ranges(release, tmp_path: Path) -> None:
    server, files = release
    server.honour_ranges = False
    dest = tmp_path / "raw"
    rel = "chb01/chb01_01.edf"
    part = dest / (rel + ".part")
    part.parent.mkdir(parents=True)
    part.write_bytes(files[rel][:100])
    _mirror(server.url, dest, cases=["chb01"])
    assert (dest / rel).read_bytes() == files[rel]


def test_changed_file_is_hashed_again_and_replaced(release, tmp_path: Path) -> None:
    server, files = release
    dest = tmp_path / "raw"
    _mirror(server.url, dest)
    rel = "chb02/chb02_01.edf"
    target = dest / rel
    target.write_bytes(b"X" + files[rel][1:])  # same size, new content
    # Linux takes mtime from a coarse clock, so a write this soon after the download can keep
    # the old mtime (CI failed this way once). Move it on, as any later edit would.
    stat = target.stat()
    os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000_000))
    assert unverified_files(dest) == [rel]
    result = _mirror(server.url, dest)
    assert result.downloaded == 1
    assert target.read_bytes() == files[rel]


def test_touched_file_is_hashed_again_but_kept(release, tmp_path: Path) -> None:
    server, _ = release
    dest = tmp_path / "raw"
    _mirror(server.url, dest)
    target = dest / "chb01" / "chb01_02.edf"
    stat = target.stat()
    os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000_000))
    before = len(server.requests)
    result = _mirror(server.url, dest)
    assert result.rehashed_ok == 1 and result.downloaded == 0
    assert len(server.requests) == before
    assert unverified_files(dest) == []


def test_transient_errors_are_retried(release, tmp_path: Path) -> None:
    server, files = release
    rel = "chb01/chb01_02.edf"
    server.failures[rel] = 2
    dest = tmp_path / "raw"
    _mirror(server.url, dest, cases=["chb01"], retries=3)
    assert len(server.served(rel)) == 3
    assert (dest / rel).read_bytes() == files[rel]


def test_gives_up_after_the_retries(release, tmp_path: Path) -> None:
    server, _ = release
    rel = "chb01/chb01_02.edf"
    server.failures[rel] = 5
    with pytest.raises(DownloadError, match="chb01_02.edf.*gave up"):
        _mirror(server.url, tmp_path / "raw", cases=["chb01"], retries=2)


def test_missing_file_fails_but_others_complete(release, tmp_path: Path) -> None:
    server, files = release
    (server.root / "chb01" / "chb01_02.edf").unlink()  # still listed in SHA256SUMS.txt
    dest = tmp_path / "raw"
    with pytest.raises(DownloadError, match=r"(?s)1 file\(s\) failed.*chb01_02.edf.*404"):
        _mirror(server.url, dest)
    assert (dest / "chb01" / "chb01_01.edf").read_bytes() == files["chb01/chb01_01.edf"]
    assert unverified_files(dest) == ["chb01/chb01_02.edf"]


def test_wrong_listed_digest_is_an_error(release, tmp_path: Path) -> None:
    server, _ = release
    sums = server.root / "SHA256SUMS.txt"
    text = sums.read_text(encoding="utf-8")
    good = hashlib.sha256((server.root / "RECORDS").read_bytes()).hexdigest()
    sums.write_text(text.replace(f"{good} RECORDS", f"{'0' * 64} RECORDS"), encoding="utf-8")
    dest = tmp_path / "raw"
    with pytest.raises(DownloadError, match="RECORDS.*mismatch after a fresh download"):
        _mirror(server.url, dest)
    assert not (dest / "RECORDS").exists()
    assert server.served("RECORDS") == [None, None]


def test_unverified_files_needs_the_checksum_list(tmp_path: Path) -> None:
    with pytest.raises(DownloadError, match="SHA256SUMS.txt is missing"):
        unverified_files(tmp_path)


def test_jobs_must_be_positive(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="jobs"):
        mirror("http://127.0.0.1:9/", tmp_path, jobs=0)
