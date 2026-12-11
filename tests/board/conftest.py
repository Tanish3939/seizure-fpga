"""Fixtures for the board tests: the repository root on ``sys.path`` (so ``import board``
works, as it does on the board), the overlay's files, and a stand-in for PYNQ.

:class:`FakeBoard` stands in for the overlay: ``seizure_accel_0`` is modelled with the
golden model (``run_windows``, ``unpack``) and follows H1-H6 and the transaction rules of
decisions D77; ``axi_dma_0`` and ``pynq.allocate`` follow PYNQ v3.0.1's simple-mode DMA
and buffers (``transfer``, ``idle``, ``error``, ``wait``, ``transferred``, ``flush``,
``invalidate``). It is a test model, not a second golden model: error 9 answers with the
status word only, which D77 refines for ``FILTER_ONLY``, a case the driver cannot cause.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from seizure.config import load_config  # noqa: E402
from seizure.golden.blob import BlobError, unpack  # noqa: E402
from seizure.golden.fixed import pack_int8_words, unpack_int16_words  # noqa: E402
from seizure.golden.vectors import layer_words, pack_samples, pack_x8, run_windows  # noqa: E402

AP_START, AP_DONE, AP_IDLE = 1, 2, 4
#: Offsets as Vitis HLS would lay them out; tests also shuffle them (H1).
OFFSETS = {
    "CTRL": 0x00,
    "GIER": 0x04,
    "IP_IER": 0x08,
    "IP_ISR": 0x0C,
    "mode": 0x10,
    "flags": 0x18,
    "n_channels": 0x20,
    "alert_thresh": 0x28,
    "status": 0x30,
    "status_ctrl": 0x34,
    "score": 0x40,
    "score_ctrl": 0x44,
    "cycles_compute": 0x50,
    "cycles_compute_ctrl": 0x54,
    "cycles_total": 0x60,
    "cycles_total_ctrl": 0x64,
    "profile_id": 0x70,
    "profile_id_ctrl": 0x74,
    "hw_version": 0x80,
    "hw_version_ctrl": 0x84,
}
CYCLES_COMPUTE = 27_700
CYCLES_TOTAL = 31_000
#: PYNQ's limit for a 23-bit length register (H7).
MAX_DMA_BYTES = (1 << 23) - 1


def _u32(value: int) -> int:
    return int(value) & 0xFFFF_FFFF


def _s32(word: int) -> int:
    word = _u32(word)
    return word - (1 << 32) if word & 0x8000_0000 else word


class FakeBuffer(np.ndarray):
    """``pynq.allocate``'s buffer: an ndarray that counts cache operations."""

    def __new__(cls, shape: Any, dtype: Any) -> FakeBuffer:
        obj = np.zeros(shape, dtype=dtype).view(cls)
        obj.flushes = 0
        obj.invalidates = 0
        obj.freed = False
        return obj

    def __array_finalize__(self, obj: Any) -> None:
        self.flushes = getattr(obj, "flushes", 0)
        self.invalidates = getattr(obj, "invalidates", 0)
        self.freed = getattr(obj, "freed", False)

    def flush(self) -> None:
        self.flushes += 1

    def invalidate(self) -> None:
        self.invalidates += 1

    def freebuffer(self) -> None:
        self.freed = True


class FakeChannel:
    """One simple-mode DMA channel."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.running = True
        self._idle = True
        self.error = False
        self.array: np.ndarray | None = None
        self.nbytes = 0
        self.transferred = 0
        self.transfers = 0

    @property
    def idle(self) -> bool:
        return self._idle

    def transfer(self, array: np.ndarray, start: int = 0, nbytes: int = 0) -> None:
        if not self._idle:
            raise RuntimeError("DMA channel not idle")
        nbytes = nbytes or array.nbytes - start
        if nbytes > MAX_DMA_BYTES:
            raise ValueError(f"transfer of {nbytes} bytes is too long")
        self.array, self.nbytes = array, nbytes
        self._idle = False
        self.transferred = 0
        self.transfers += 1

    def wait(self) -> None:
        if not self._idle:
            raise AssertionError(f"{self.name}: wait() before idle hangs in PYNQ (no timeout)")
        if self.error:
            raise RuntimeError("DMA error")

    def complete(self, nbytes: int) -> None:
        self.transferred = nbytes
        self._idle = True


class FakeDMA:
    """``axi_dma_0``: two channels and the status registers the timeout dump reads."""

    def __init__(self) -> None:
        self.sendchannel = FakeChannel("send")
        self.recvchannel = FakeChannel("receive")

    def read(self, offset: int) -> int:
        channel = {0x04: self.sendchannel, 0x34: self.recvchannel}.get(offset)
        if channel is None:
            return 0
        return (0x2 if channel.idle else 0x0) | (0x10 if channel.error else 0x0)


@dataclass(frozen=True)
class Call:
    mode: int
    flags: int
    n_channels: int
    words_in: int
    words_out: int
    error: int


class FakeBoard:
    """The overlay: the accelerator's registers and behaviour, and the DMA."""

    def __init__(self, params: dict[str, Any], offsets: dict[str, int] | None = None) -> None:
        self.params = params
        self.offsets = dict(OFFSETS if offsets is None else offsets)
        self._names = {offset: name.lower() for name, offset in self.offsets.items()}
        self.dma = FakeDMA()
        self.hw_version = int(params["HW_VERSION"])  # what the IP reports
        self.hang = False  # ap_start does nothing, so the call times out
        self.extra_word = False  # a successful call sends one word too many
        self.calls: list[Call] = []
        self.downloads: list[str] = []
        self.buffers: list[FakeBuffer] = []
        self.reset_pl()
        names = self.offsets
        attrs = {
            name: property(lambda _self, a=offset: types.SimpleNamespace(address=a))
            for name, offset in names.items()
        }
        self.ip = types.SimpleNamespace(
            register_map=type("RegisterMapseizure_accel", (), attrs)(),
            read=self.read,
            write=self.write,
        )

    def reset_pl(self) -> None:
        """A new bitstream: no profile, zero filter state, zero registers (D77)."""
        self.regs = dict.fromkeys(self._names.values(), 0)
        self.profile = None
        self.state: np.ndarray | None = None
        self.settled = 0
        self.alert = False
        self.done = False

    # ------------------------------------------------------------------ registers

    def read(self, offset: int) -> int:
        name = self._names[offset]
        if name == "ctrl":
            value = (AP_DONE if self.done else 0) | AP_IDLE
            self.done = False  # clear on read
            return value
        return _u32(self.regs[name])

    def write(self, offset: int, value: int) -> None:
        name = self._names[offset]
        if not 0 <= value <= 0xFFFF_FFFF:
            raise ValueError(f"MMIO writes 32-bit words, got {value}")
        if name == "ctrl":
            if value & AP_START:
                self._start()
            return
        self.regs[name] = value

    # ---------------------------------------------------------------------- calls

    def _start(self) -> None:
        if self.hang:
            return
        mode = self.regs["mode"] & 0x7
        flags = self.regs["flags"] & 0xFF
        n_ch = self.regs["n_channels"] & 0xF
        send, recv = self.dma.sendchannel, self.dma.recvchannel
        if send.idle or send.array is None:
            words_in = np.zeros(0, dtype=np.uint32)
        else:
            words_in = np.asarray(send.array[: send.nbytes // 4], dtype=np.uint32).copy()
        out, consumed, err = self._execute(
            mode, flags, n_ch, _s32(self.regs["alert_thresh"]), words_in
        )
        status = (
            (1 if self.profile is not None else 0)
            | (2 if err else 0)
            | (4 if self.alert else 0)
            | (8 if self.settled >= self.params["SETTLE_SAMPLES"] else 0)
            | (err << 8)
        )
        if err or mode == 0:
            out = [status]
        elif self.extra_word:
            out = [*out, 0]
        self.regs["status"] = status
        self.regs["profile_id"] = self.profile.profile_id if self.profile is not None else 0
        self.regs["hw_version"] = self.hw_version
        self.regs["cycles_total"] = CYCLES_TOTAL
        self.calls.append(Call(mode, flags, n_ch, len(words_in), len(out), err))
        if not recv.idle and recv.array is not None:
            if len(out) * 4 > recv.nbytes:
                recv.error = True
            else:
                recv.array[: len(out)] = np.asarray(out, dtype=np.uint64).astype(np.uint32)
                recv.complete(4 * len(out))
        if not send.idle and consumed == len(words_in):
            send.complete(send.nbytes)  # else the IP stopped reading: MM2S stays busy
        self.done = True

    def _execute(
        self, mode: int, flags: int, n_ch: int, thr: int, words_in: np.ndarray
    ) -> tuple[list[int], int, int]:
        if mode == 0:
            try:
                profile = unpack(words_in.astype("<u4").tobytes(), arch_id=self.params["ARCH_ID"])
            except BlobError as exc:
                return [], len(words_in), exc.code
            self.profile = profile
            self.alert = False
            return [], len(words_in), 0
        if mode > 5:
            return [], 0, 8
        if self.profile is None:
            return [], len(words_in), 7
        if n_ch != self.profile.n_channels:
            return [], len(words_in), 5
        if len(words_in) != n_ch * 256:
            self.settled = 0
            return [], len(words_in), 9
        samples = unpack_int16_words(words_in, n_ch * 512).reshape(512, n_ch).T.astype(np.int16)
        expected, self.state = run_windows(
            self.profile, samples[None], np.array([flags & 3]), state=self.state
        )
        if flags & 1:
            self.settled = 0
        if not flags & 2:
            self.settled = min(self.settled + 512, int(self.params["SETTLE_SAMPLES"]))
        score = int(expected.score[0])
        if mode != 5:
            self.regs["score"] = _u32(score)
            self.regs["cycles_compute"] = CYCLES_COMPUTE
            self.alert = score > thr
        if mode == 1:
            out = [_u32(score), CYCLES_COMPUTE]
        elif mode == 2:
            g = pack_int8_words(expected.layers["g"][0], signed=False)
            out = [*map(int, g), _u32(score), CYCLES_COMPUTE]
        elif mode == 3:
            out = [*map(int, pack_x8(expected.x8)), _u32(score)]
        elif mode == 4:
            out = [*map(int, layer_words(expected.layers, 0)), _u32(score)]
        else:
            out = [int(w) for w in pack_samples(expected.y16)]
        return out, len(words_in), 0


def make_pynq(board: FakeBoard) -> types.ModuleType:
    """A ``pynq`` module whose overlay is ``board``."""
    module = types.ModuleType("pynq")

    def overlay(bitfile: str, download: bool = True) -> types.SimpleNamespace:
        if download:
            board.downloads.append(str(bitfile))
            board.reset_pl()
        return types.SimpleNamespace(axi_dma_0=board.dma, seizure_accel_0=board.ip)

    def allocate(shape: Any, dtype: Any = "u4", target: Any = None, **kwargs: Any) -> FakeBuffer:
        buf = FakeBuffer(shape, dtype)
        board.buffers.append(buf)
        return buf

    module.Overlay = overlay  # type: ignore[attr-defined]
    module.allocate = allocate  # type: ignore[attr-defined]
    return module


# ------------------------------------------------------------------------------ fixtures


@pytest.fixture(scope="session")
def gen_params() -> types.ModuleType:
    path = REPO_ROOT / "hw" / "scripts" / "gen_params.py"
    spec = importlib.util.spec_from_file_location("board_tests_gen_params", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def overlay_params(gen_params: types.ModuleType) -> dict[str, Any]:
    """``seizure_accel.json`` as ``make bitstream`` writes it for the default config."""
    cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    return json.loads(gen_params.render_overlay_json(cfg))


def write_overlay(directory: Path, params: dict[str, Any]) -> Path:
    """The overlay's three files; returns the ``.bit``."""
    directory.mkdir(parents=True, exist_ok=True)
    bit = directory / "seizure_accel.bit"
    bit.write_bytes(b"not a bitstream")
    bit.with_suffix(".hwh").write_text("<not-a-handoff/>", encoding="utf-8")
    bit.with_suffix(".json").write_text(json.dumps(params), encoding="utf-8")
    return bit


@pytest.fixture(scope="session")
def fakes() -> types.SimpleNamespace:
    """The stand-in's parts, for tests that build a board of their own."""
    return types.SimpleNamespace(
        FakeBoard=FakeBoard, make_pynq=make_pynq, write_overlay=write_overlay, OFFSETS=OFFSETS
    )


@pytest.fixture
def overlay(tmp_path: Path, overlay_params: dict[str, Any]) -> Path:
    return write_overlay(tmp_path / "overlay", overlay_params)


@pytest.fixture
def board(monkeypatch: pytest.MonkeyPatch, overlay_params: dict[str, Any]) -> FakeBoard:
    """A stand-in overlay, installed as the ``pynq`` module."""
    fake = FakeBoard(overlay_params)
    monkeypatch.setitem(sys.modules, "pynq", make_pynq(fake))
    return fake


@pytest.fixture(scope="session")
def sample_set() -> Any:
    from seizure.golden.vectors import read_set

    return read_set(REPO_ROOT / "vectors" / "sample")
