"""Fixtures for the data-pipeline tests: synthetic EDF files and a local HTTP mirror."""

from __future__ import annotations

import hashlib
import http.server
import re
import threading
import urllib.parse
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from pyedflib import highlevel

if TYPE_CHECKING:
    from seizure.data.timeline import Timeline

EdfWriter = Callable[..., Path]


@pytest.fixture
def write_edf() -> EdfWriter:
    """Write an EDF file from int16-range digital samples ``[n_channels, n_samples]``.

    ``scales`` gives ``(physical_min, physical_max, digital_min, digital_max)`` per
    channel; the default is CHB-MIT's ``(-800, 800, -2048, 2047)`` µV.
    """

    def _write(
        path: Path,
        labels: Sequence[str],
        data: np.ndarray,
        start: datetime,
        *,
        fs: float = 256,
        scales: Sequence[tuple[float, float, int, int]] | None = None,
        dimension: str = "uV",
    ) -> Path:
        data = np.asarray(data)
        assert data.shape[0] == len(labels)
        headers = []
        for index, label in enumerate(labels):
            pmin, pmax, dmin, dmax = scales[index] if scales else (-800.0, 800.0, -2048, 2047)
            headers.append(
                highlevel.make_signal_header(
                    label,
                    dimension=dimension,
                    sample_frequency=fs,
                    physical_min=pmin,
                    physical_max=pmax,
                    digital_min=dmin,
                    digital_max=dmax,
                )
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        highlevel.write_edf(
            str(path),
            [row.astype(np.int32) for row in data],
            headers,
            highlevel.make_header(startdate=start),
            digital=True,
        )
        return path

    return _write


@dataclass
class Mirror:
    """State of the local HTTP server: what it serves and what it was asked for."""

    root: Path
    url: str = ""
    requests: list[tuple[str, str | None]] = field(default_factory=list)
    failures: dict[str, int] = field(default_factory=dict)  # path -> 503s still to send
    bytes_sent: int = 0
    honour_ranges: bool = True

    def write_sums(self, name: str = "SHA256SUMS.txt") -> dict[str, str]:
        """Write a PhysioNet-style ``<digest> <path>`` list of every served file."""
        sums = {}
        for path in sorted(self.root.rglob("*")):
            if path.is_file() and path.name != name:
                rel = path.relative_to(self.root).as_posix()
                sums[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
        text = "".join(f"{digest} {rel}\n" for rel, digest in sums.items())
        (self.root / name).write_text(text, encoding="utf-8")
        return sums

    def served(self, rel: str) -> list[str | None]:
        """Range headers of every request for ``rel``."""
        return [rng for path, rng in self.requests if path == rel]


class _Handler(http.server.BaseHTTPRequestHandler):
    server: _Server

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        state = self.server.mirror
        rel = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path.lstrip("/"))
        state.requests.append((rel, self.headers.get("Range")))
        if state.failures.get(rel, 0) > 0:
            state.failures[rel] -= 1
            self.send_error(503, "try again")
            return
        path = state.root / rel
        if not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        wanted = self.headers.get("Range")
        if wanted and state.honour_ranges:
            match = re.fullmatch(r"bytes=(\d+)-", wanted)
            assert match, wanted
            first = int(match.group(1))
            if first >= len(data):
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(data)}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body = data[first:]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {first}-{len(data) - 1}/{len(data)}")
        else:
            body = data
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        state.bytes_sent += len(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


class _Server(http.server.ThreadingHTTPServer):
    mirror: Mirror


@pytest.fixture
def http_mirror(tmp_path: Path) -> Iterator[Mirror]:
    """A local HTTP server for ``tmp_path/server`` with range requests and injected 503s."""
    root = tmp_path / "server"
    root.mkdir()
    server = _Server(("127.0.0.1", 0), _Handler)
    server.mirror = Mirror(root=root, url=f"http://127.0.0.1:{server.server_port}/")
    thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
    thread.start()
    try:
        yield server.mirror
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


TimelineFactory = Callable[..., "Timeline"]


@pytest.fixture
def make_timeline() -> TimelineFactory:
    """Build a :class:`Timeline` directly from ``(start_s, duration_s[, usable])`` segments
    and ``(onset_s, offset_s)`` seizures, without any EDF file."""
    from seizure.data.timeline import Segment, Seizure, Timeline

    def _make(
        segments: Sequence[tuple],
        seizures: Sequence[tuple[float, float]] = (),
        *,
        fs: float = 256.0,
        case: str = "chb90",
    ) -> Timeline:
        segs = []
        for index, spec in enumerate(segments):
            start, duration, *rest = spec
            segs.append(
                Segment(
                    file=f"{case}_{index + 1:02d}.edf",
                    start_s=float(start),
                    n_samples=round(duration * fs),
                    usable=bool(rest[0]) if rest else True,
                    header_start="2076-11-06T00:00:00",
                )
            )
        segs.sort(key=lambda s: s.start_s)
        ends = [s.start_s + s.n_samples / fs for s in segs]
        gaps = tuple(
            (end, nxt.start_s)
            for end, nxt in zip(ends, segs[1:], strict=False)
            if nxt.start_s > end
        )
        zs = []
        for onset, offset in sorted(seizures):
            owner = next(
                (s.file for s, end in zip(segs, ends, strict=True) if s.start_s <= onset < end),
                "unrecorded",
            )
            zs.append(Seizure(owner, float(onset), float(offset)))
        return Timeline(
            case=case,
            fs=fs,
            channels=("FP1-F7", "F7-T7", "FP2-F8", "F8-T8"),
            origin="2076-11-06T00:00:00",
            uv_per_count=1600 / 4095,
            segments=tuple(segs),
            seizures=tuple(zs),
            gaps=gaps,
        )

    return _make
