"""Mirror CHB-MIT (Task 1.1) or Siena (Task 10.4) from PhysioNet with SHA-256 checks
and resume (SPEC.md).

The project's ``SHA256SUMS.txt`` lists every file of the release. :func:`mirror`
downloads each listed file (all cases, or the cases asked for) into the raw data
directory, resumes partial downloads from their ``.part`` file with an HTTP range
request, and only renames a file into place once its SHA-256 matches the list.

A small stamp file, ``.verified.json``, remembers the size, modification time and
digest of every verified file. A re-run therefore touches neither the network nor the
file contents when everything is complete: it is a no-op. A file whose size or
modification time changed since it was verified is hashed again, and downloaded again
if the digest no longer matches.
"""

from __future__ import annotations

import errno
import hashlib
import http.client
import json
import logging
import os
import re
import ssl
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

__all__ = [
    "CHBMIT_URL",
    "SIENA_URL",
    "SUMS_NAME",
    "DownloadError",
    "MirrorResult",
    "case_of",
    "mirror",
    "parse_sha256sums",
    "select_files",
    "sha256_file",
    "unverified_files",
]

log = logging.getLogger(__name__)

#: The CHB-MIT release that Task 1.1 mirrors.
CHBMIT_URL = "https://physionet.org/files/chbmit/1.0.0/"
SIENA_URL = "https://physionet.org/files/siena-scalp-eeg/1.0.0/"
SUMS_NAME = "SHA256SUMS.txt"
STAMP_NAME = ".verified.json"
PART_SUFFIX = ".part"
USER_AGENT = "seizure-fpga-mirror/1.0 (research demonstrator)"
CHUNK_BYTES = 1 << 20
CASE_RE = re.compile(r"chb\d{2}|PN\d{2}")  # CHB-MIT's case folders, Siena's patients'

_SUMS_LINE = re.compile(r"([0-9a-fA-F]{64})\s+\*?(\S.*)")
_TRANSIENT = (
    urllib.error.URLError,
    http.client.HTTPException,
    ConnectionError,
    TimeoutError,
    ssl.SSLError,
)


class DownloadError(RuntimeError):
    """A file could not be mirrored and verified."""


@dataclass(frozen=True)
class MirrorResult:
    """What one :func:`mirror` run did."""

    files: int  # files selected from SHA256SUMS.txt
    already_verified: int  # complete and unchanged since their last check
    rehashed_ok: int  # present, hashed again and still correct
    downloaded: int  # fetched (fully or by resuming) and verified
    bytes_fetched: int

    @property
    def was_noop(self) -> bool:
        return self.downloaded == 0 and self.rehashed_ok == 0


def parse_sha256sums(text: str) -> dict[str, str]:
    """Map each relative path in a ``sha256sum``-style listing to its lowercase digest.

    Accepts one or more spaces between digest and path, and an optional ``*`` (binary
    mode). A path listed twice with the same digest is kept once; with two different
    digests it is an error. Paths must be relative and stay inside the mirror.
    """
    sums: dict[str, str] = {}
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        match = _SUMS_LINE.fullmatch(line)
        if not match:
            raise DownloadError(f"{SUMS_NAME} line {lineno} is not '<sha256> <path>': {raw!r}")
        digest, name = match.group(1).lower(), match.group(2).strip()
        name = name.removeprefix("./")
        _check_relpath(name, lineno)
        if sums.get(name, digest) != digest:
            raise DownloadError(f"{SUMS_NAME} lists {name} twice with different digests")
        sums[name] = digest
    if not sums:
        raise DownloadError(f"{SUMS_NAME} lists no files")
    return sums


def case_of(relpath: str) -> str | None:
    """The case directory a path belongs to (``chb01/chb01_03.edf`` -> ``chb01``, and
    Siena's ``PN01/PN01-1.edf`` -> ``PN01``)."""
    parts = PurePosixPath(relpath).parts
    if len(parts) > 1 and CASE_RE.fullmatch(parts[0]):
        return parts[0]
    return None


def select_files(sums: Mapping[str, str], cases: Iterable[str] | None) -> dict[str, str]:
    """The listed files to mirror: every file of the chosen cases plus the top-level files.

    ``cases=None`` selects everything. Asking for a case the listing does not have is an
    error, so a typo cannot silently download nothing.
    """
    if cases is None:
        return dict(sums)
    wanted = set(cases)
    available = {case for case in map(case_of, sums) if case}
    unknown = wanted - available
    if unknown:
        raise DownloadError(
            f"unknown case(s) {', '.join(sorted(unknown))}; "
            f"{SUMS_NAME} has {', '.join(sorted(available))}"
        )
    return {name: digest for name, digest in sums.items() if case_of(name) in wanted | {None}}


def unverified_files(dest: Path, cases: Iterable[str] | None = None) -> list[str]:
    """Listed files of the chosen cases that are missing or changed since verification.

    Reads only ``SHA256SUMS.txt`` and the ``.verified.json`` stamps, never the network.
    An empty list means the mirror is complete for those cases.
    """
    dest = Path(dest)
    sums_path = dest / SUMS_NAME
    if not sums_path.is_file():
        raise DownloadError(f"{sums_path} is missing; run `seizure download` first")
    selected = select_files(parse_sha256sums(sums_path.read_text(encoding="utf-8")), cases)
    stamps = _Stamps(dest / STAMP_NAME)
    return [
        name
        for name, digest in sorted(selected.items())
        if not stamps.matches(name, dest / name, digest)
    ]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def mirror(
    base_url: str,
    dest: Path,
    cases: Iterable[str] | None = None,
    *,
    jobs: int = 4,
    retries: int = 5,
    timeout_s: float = 60.0,
    backoff_s: float = 5.0,
) -> MirrorResult:
    """Mirror ``base_url`` into ``dest``, verifying every file against ``SHA256SUMS.txt``.

    ``SHA256SUMS.txt`` is fetched once and kept; delete it to fetch a fresh copy. Files
    are downloaded ``jobs`` at a time. Network errors are retried ``retries`` times with
    a growing pause, resuming from the partial file each time.
    """
    if jobs < 1:
        raise ValueError("jobs must be at least 1")
    base_url = base_url if base_url.endswith("/") else base_url + "/"
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    fetcher = _Fetcher(base_url, dest, retries=retries, timeout_s=timeout_s, backoff_s=backoff_s)

    sums_path = dest / SUMS_NAME
    if not sums_path.is_file():
        log.info("fetching %s%s", base_url, SUMS_NAME)
        fetcher.fetch(SUMS_NAME, digest=None)
    selected = select_files(parse_sha256sums(sums_path.read_text(encoding="utf-8")), cases)

    stamps = _Stamps(dest / STAMP_NAME)
    counts = {"verified": 0, "rehashed": 0, "downloaded": 0}
    todo: list[tuple[str, str]] = []
    for name, digest in sorted(selected.items()):
        if stamps.matches(name, dest / name, digest):
            counts["verified"] += 1
        else:
            todo.append((name, digest))  # missing, partial, changed or never checked

    if not todo:
        log.info("all %d files present and verified; nothing to do", len(selected))
        return MirrorResult(len(selected), counts["verified"], 0, 0, 0)

    log.info(
        "%d of %d files need checking or downloading (%d already verified)",
        len(todo),
        len(selected),
        counts["verified"],
    )
    started = time.monotonic()
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(fetcher.ensure, name, digest): name for name, digest in todo}
        for done, future in enumerate(as_completed(futures), 1):
            name = futures[future]
            try:
                outcome = future.result()
            except (DownloadError, OSError) as exc:
                failures.append(f"{name}: {exc}")
                log.error("%s: %s", name, exc)
                continue
            counts[outcome] += 1
            stamps.record(name, dest / name, selected[name])
            if done % 10 == 0 or done == len(todo):
                elapsed = max(time.monotonic() - started, 1e-9)
                log.info(
                    "%d/%d done, %.2f GB fetched at %.1f MB/s",
                    done,
                    len(todo),
                    fetcher.bytes_fetched / 1e9,
                    fetcher.bytes_fetched / 1e6 / elapsed,
                )
    stamps.save()
    if failures:
        raise DownloadError(
            f"{len(failures)} file(s) failed; re-run to resume:\n  " + "\n  ".join(failures)
        )
    return MirrorResult(
        files=len(selected),
        already_verified=counts["verified"],
        rehashed_ok=counts["rehashed"],
        downloaded=counts["downloaded"],
        bytes_fetched=fetcher.bytes_fetched,
    )


class _Fetcher:
    """Downloads single files with resume, retries and verification. Thread-safe."""

    def __init__(
        self, base_url: str, dest: Path, *, retries: int, timeout_s: float, backoff_s: float
    ) -> None:
        self.base_url = base_url
        self.dest = dest
        self.retries = retries
        self.timeout_s = timeout_s
        self.backoff_s = backoff_s
        self._lock = threading.Lock()
        self.bytes_fetched = 0

    def ensure(self, name: str, digest: str) -> str:
        """Make ``dest/name`` complete and correct. Returns ``rehashed`` or ``downloaded``."""
        target = self.dest / name
        if target.is_file():
            if sha256_file(target) == digest:
                return "rehashed"
            log.warning("%s does not match %s; downloading it again", name, SUMS_NAME)
            target.unlink()
        self.fetch(name, digest)
        return "downloaded"

    def fetch(self, name: str, digest: str | None) -> None:
        """Download ``name`` via its ``.part`` file, verify it, then rename it into place."""
        target = self.dest / name
        part = target.with_name(target.name + PART_SUFFIX)
        target.parent.mkdir(parents=True, exist_ok=True)
        url = self.base_url + name
        restarted = False
        attempt = 0
        while True:
            try:
                self._download_into(url, part)
            except _TRANSIENT as exc:
                attempt += 1
                if attempt > self.retries:
                    raise DownloadError(f"{name}: gave up after {attempt} attempts: {exc}") from exc
                pause = self.backoff_s * attempt
                log.warning("%s: %s; retrying in %.0f s (attempt %d)", name, exc, pause, attempt)
                time.sleep(pause)
                continue
            except OSError as exc:
                if exc.errno == errno.ENOSPC:
                    raise DownloadError(f"{name}: no space left on {self.dest}") from exc
                raise
            if digest is None or sha256_file(part) == digest:
                os.replace(part, target)
                return
            part.unlink()
            if restarted:
                raise DownloadError(f"{name}: SHA-256 mismatch after a fresh download")
            log.warning("%s: SHA-256 mismatch; discarding the partial file and starting over", name)
            restarted = True

    def _download_into(self, url: str, part: Path) -> None:
        offset = part.stat().st_size if part.exists() else 0
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        if offset:
            request.add_header("Range", f"bytes={offset}-")
        try:
            response = urllib.request.urlopen(request, timeout=self.timeout_s)
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and offset:
                return  # the partial file is already complete; verification decides
            if exc.code in (408, 429) or exc.code >= 500:
                raise  # transient: retried by the caller
            raise DownloadError(f"{url}: HTTP {exc.code} {exc.reason}") from exc
        with response:
            mode = "wb"
            if offset and response.status == 206:
                content_range = response.headers.get("Content-Range", "")
                match = re.match(r"bytes (\d+)-", content_range)
                if not match or int(match.group(1)) != offset:
                    raise DownloadError(f"{url}: bad Content-Range {content_range!r}")
                mode = "ab"
            with part.open(mode) as fh:
                while chunk := response.read(CHUNK_BYTES):
                    fh.write(chunk)
                    with self._lock:
                        self.bytes_fetched += len(chunk)


class _Stamps:
    """The ``.verified.json`` record of files whose digest has been checked."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.entries: dict[str, dict[str, object]] = {}
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                log.warning("ignoring unreadable %s; every file will be hashed again", path)
                data = {}
            if isinstance(data, dict):
                self.entries = {k: v for k, v in data.items() if isinstance(v, dict)}

    def matches(self, name: str, target: Path, digest: str) -> bool:
        entry = self.entries.get(name)
        if entry is None or entry.get("sha256") != digest:
            return False
        try:
            st = target.stat()
        except OSError:
            return False
        return entry.get("size") == st.st_size and entry.get("mtime_ns") == st.st_mtime_ns

    def record(self, name: str, target: Path, digest: str) -> None:
        st = target.stat()
        self.entries[name] = {"sha256": digest, "size": st.st_size, "mtime_ns": st.st_mtime_ns}
        self.save()

    def save(self) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.entries, indent=0, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.path)


def _check_relpath(name: str, lineno: int) -> None:
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or any(p in ("", ".", "..") for p in path.parts):
        raise DownloadError(f"{SUMS_NAME} line {lineno}: unsafe path {name!r}")
