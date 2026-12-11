"""Driver of the seizure_accel overlay on the PYNQ-Z2 (SPEC.md, Task 9.2).

:class:`SeizureAccel` loads the overlay with ``pynq.Overlay``, then drives the
accelerator (``seizure_accel_0``) and its DMA (``axi_dma_0``) one transaction at a time,
as the hardware contract describes (H1-H7):

1. The overlay's parameters come from ``<bitfile>.json``, which ``make bitstream`` writes
   next to the ``.bit`` and ``.hwh`` from the same config as the HLS header. The driver
   refuses to run unless they match the contract and the golden model's architecture
   table for their ``ARCH_ID`` (``board/_golden/arch.py``): ``HW_VERSION``, the window
   length and every layer's shape, which set the size of each mode's output.
2. Register offsets come from the overlay's register map, ``ip.register_map``, by
   name (H1: never hard-coded). After that every access is a plain MMIO read or write.
3. On construction the driver makes one call in mode 7, which is not a mode (H2): the
   accelerator answers error 8 with its status word, reads no input and touches neither
   the profile nor the filter (D77). The call checks the DMA path and fills the
   ``hw_version`` register, which must equal ``HW_VERSION``.
4. Each call writes the scalars, starts the receive channel, then the send channel, sets
   ``ap_start``, waits for both channels, then polls ``ap_done``, all within ``timeout_s``
   (default 50 ms). PYNQ's own ``wait()`` has no time limit, so the driver polls the
   channels' idle and error bits itself. A timeout raises :class:`AccelTimeout` with a
   dump of the accelerator's and the DMA's registers.
5. A failed call (status bit 1) ends with the status word only (D77) and raises
   :class:`AccelError` with the H6 code; :meth:`SeizureAccel.load_profile` raises its
   subclass :class:`ProfileError`. A successful call must return exactly the mode's
   word count (H2).

Windows are int16 ``(n_channels, 512)``. They are packed as H3 (time-major,
channel-minor, two samples per word, the first in bits 15:0) and the outputs unpacked
with NumPy views, without Python loops over samples. DMA buffers are allocated once,
sized for the largest transfer, and reused; each transfer flushes them before and
invalidates the receive buffer after.

The overlay's interrupts are not used (decisions D82): PYNQ needs an AXI interrupt
controller for them, which H7's block design does not have.

Standard library, NumPy and ``pynq`` only (R11); ``pynq`` is imported when an instance
is made, so the host tests can stand in for it.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from board._golden.arch import (
    ALLOWED_N_CHANNELS,
    HEAD_CHANNELS,
    HW_VERSION,
    arch_layers,
    layer_lengths,
)
from board._golden.blob import blob_words

__all__ = [
    "ACCEL_CELL",
    "DMA_CELL",
    "ERRORS",
    "H1_ARGS",
    "MODES",
    "WINDOW",
    "AccelError",
    "AccelTimeout",
    "OverlayMismatch",
    "ProfileError",
    "SeizureAccel",
    "check_overlay_params",
    "decode_status",
    "layer_shapes",
    "output_words",
    "read_overlay_params",
    "register_offsets",
]

#: Cell names in the block design (H7).
ACCEL_CELL = "seizure_accel_0"
DMA_CELL = "axi_dma_0"
#: Samples per window (H3).
WINDOW = 512
#: Modes (H2).
LOAD_PROFILE, INFER, FEATURES, DEBUG_TAP, DEBUG_LAYERS, FILTER_ONLY = range(6)
MODES = {
    LOAD_PROFILE: "LOAD_PROFILE",
    INFER: "INFER",
    FEATURES: "FEATURES",
    DEBUG_TAP: "DEBUG_TAP",
    DEBUG_LAYERS: "DEBUG_LAYERS",
    FILTER_ONLY: "FILTER_ONLY",
}
#: Not a mode: the construction probe, answered with error 8 (D77).
PROBE_MODE = 7
#: ``flags`` bits (H1).
RESET_FILTER = 1
BYPASS_FILTER = 2
#: ``status`` bits (H1); bits 8-15 hold the error code.
STATUS_LOADED = 1 << 0
STATUS_FAILED = 1 << 1
STATUS_ALERT = 1 << 2
STATUS_SETTLED = 1 << 3
#: Error codes in ``status[15:8]`` (H6).
ERRORS = {
    0: "OK",
    1: "bad magic",
    2: "bad version",
    3: "bad length",
    4: "arch mismatch",
    5: "channel mismatch",
    6: "CRC failure",
    7: "no profile loaded",
    8: "bad mode",
    9: "stream length error",
}
ERR_BAD_MODE = 8
#: H1's scalar arguments; Vitis HLS assigns their offsets.
H1_INPUTS = ("mode", "flags", "n_channels", "alert_thresh")
H1_OUTPUTS = ("status", "score", "cycles_compute", "cycles_total", "profile_id", "hw_version")
H1_ARGS = H1_INPUTS + H1_OUTPUTS
#: Vitis HLS's block-level control register (ap_ctrl_hs) and its bits.
CTRL = "CTRL"
AP_START = 1 << 0
AP_DONE = 1 << 1
#: AXI DMA registers for the timeout dump (AMD PG021): control, status and length of
#: each channel. These belong to AMD's DMA IP, not to the accelerator, so H1's rule
#: does not apply.
DMA_REGISTERS = {
    "MM2S_DMACR": 0x00,
    "MM2S_DMASR": 0x04,
    "MM2S_LENGTH": 0x28,
    "S2MM_DMACR": 0x30,
    "S2MM_DMASR": 0x34,
    "S2MM_LENGTH": 0x58,
}
DEFAULT_TIMEOUT_S = 0.05
#: The parameters ``<bitfile>.json`` must hold (``hw/scripts/gen_params.py``).
LAYER_KEYS = ("COUT", "K", "S", "D", "PAD", "POOL", "LIN", "LOUT")
PARAM_KEYS = ("ARCH_ID", "HW_VERSION", "MAX_CH", "WIN", "BLOB_MAX_WORDS") + tuple(
    f"L{i}_{key}" for i in (1, 2, 3) for key in LAYER_KEYS
)


class AccelError(RuntimeError):
    """A call the accelerator failed (``code``, H6) or the driver could not complete."""

    def __init__(self, message: str, code: int | None = None, mode: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.mode = mode


class ProfileError(AccelError):
    """``LOAD_PROFILE`` failed; ``code`` is the loader's H6 error code."""


class AccelTimeout(AccelError):
    """A call did not finish within the timeout; ``registers`` holds the register dump."""

    def __init__(self, message: str, registers: dict[str, int], mode: int | None = None) -> None:
        dump = ", ".join(f"{name}=0x{value:08X}" for name, value in registers.items())
        super().__init__(f"{message}; registers: {dump}", None, mode)
        self.registers = registers


class OverlayMismatch(RuntimeError):
    """The overlay does not match the contract or the golden model; the driver refuses it."""


# ------------------------------------------------------------------- overlay parameters


def read_overlay_params(bitfile: str | Path) -> dict[str, Any]:
    """``<bitfile>.json``: the parameters the overlay was built with."""
    path = Path(bitfile).with_suffix(".json")
    try:
        params = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise OverlayMismatch(
            f"no readable {path} ({exc}); make bitstream writes it next to the .bit and .hwh"
        ) from exc
    if not isinstance(params, dict):
        raise OverlayMismatch(f"{path} does not hold a JSON object")
    return params


def layer_shapes(arch_id: int, window: int = WINDOW) -> dict[str, tuple[int, ...]]:
    """``DEBUG_LAYERS``' tensors (H2): each layer's pooled output ``(channels, length)``,
    channel-major, then ``g``."""
    shapes: dict[str, tuple[int, ...]] = {}
    for i, (layer, (_, pooled)) in enumerate(
        zip(arch_layers(arch_id), layer_lengths(arch_id, window), strict=True), start=1
    ):
        shapes[f"conv{i}"] = (layer.out, pooled)
    shapes["g"] = (HEAD_CHANNELS,)
    return shapes


def check_overlay_params(params: dict[str, Any], n_channels: int) -> list[str]:
    """Every way ``params`` differ from H1-H3 and from the golden architecture table."""
    missing = [key for key in PARAM_KEYS if not isinstance(params.get(key), int)]
    if missing:
        return [f"no integer {', '.join(missing)}"]
    problems = []
    if params["HW_VERSION"] != HW_VERSION:
        problems.append(f"HW_VERSION 0x{params['HW_VERSION']:08X}, the driver's 0x{HW_VERSION:08X}")
    if params["WIN"] != WINDOW:
        problems.append(f"WIN {params['WIN']}, H3's {WINDOW}")
    if n_channels not in ALLOWED_N_CHANNELS or n_channels > params["MAX_CH"]:
        problems.append(f"{n_channels} channels: allowed {ALLOWED_N_CHANNELS} up to MAX_CH")
    arch_id = params["ARCH_ID"]
    try:
        layers = arch_layers(arch_id)
        lengths = layer_lengths(arch_id, params["WIN"])
    except ValueError as exc:
        return [*problems, f"ARCH_ID {arch_id}: {exc}"]
    length = params["WIN"]
    for i, (layer, (conv, _)) in enumerate(zip(layers, lengths, strict=True), start=1):
        golden = {
            "COUT": layer.out,
            "K": layer.k,
            "S": layer.stride,
            "D": layer.dilation,
            "PAD": layer.pad,
            "POOL": layer.pool,
            "LIN": length,
            "LOUT": conv,
        }
        for key, value in golden.items():
            if params[f"L{i}_{key}"] != value:
                problems.append(f"L{i}_{key} {params[f'L{i}_{key}']}, ARCH_ID {arch_id}'s {value}")
        length = conv // layer.pool
    if not problems and params["BLOB_MAX_WORDS"] < blob_words(arch_id, n_channels):
        problems.append(f"BLOB_MAX_WORDS {params['BLOB_MAX_WORDS']} below a blob's length")
    return problems


def output_words(mode: int, n_channels: int, arch_id: int) -> int:
    """Words a successful call in ``mode`` sends (H2)."""
    if mode == LOAD_PROFILE:
        return 1
    if mode == INFER:
        return 2
    if mode == FEATURES:
        return -(-HEAD_CHANNELS // 4) + 2
    if mode == DEBUG_TAP:
        return n_channels * WINDOW // 4 + 1
    if mode == DEBUG_LAYERS:
        return sum(-(-int(np.prod(s)) // 4) for s in layer_shapes(arch_id).values()) + 1
    if mode == FILTER_ONLY:
        return n_channels * WINDOW // 2
    raise ValueError(f"mode {mode} is not one of H2's: {sorted(MODES)}")


# --------------------------------------------------------------------------- registers


def register_offsets(register_map: Any) -> dict[str, int]:
    """Byte offsets of ``CTRL`` and every H1 argument, by name from PYNQ's register map
    (H1). Names match without regard to case, as the Phase 8 gate matches them."""
    names = {name.lower(): name for name in dir(register_map) if not name.startswith("_")}
    offsets: dict[str, int] = {}
    missing = []
    for key in (CTRL, *H1_ARGS):
        attr = names.get(key.lower())
        if attr is None:
            missing.append(key)
        else:
            offsets[key] = int(getattr(register_map, attr).address)
    if missing:
        raise OverlayMismatch(f"{ACCEL_CELL}'s register map has no {', '.join(missing)}")
    return offsets


def decode_status(status: int) -> dict[str, Any]:
    """H1's ``status`` word, field by field."""
    code = (status >> 8) & 0xFF
    return {
        "status": status,
        "profile_loaded": bool(status & STATUS_LOADED),
        "failed": bool(status & STATUS_FAILED),
        "alert": bool(status & STATUS_ALERT),
        "settled": bool(status & STATUS_SETTLED),
        "error": code,
        "error_name": ERRORS.get(code, "unknown"),
    }


def _int32(word: int) -> int:
    word &= 0xFFFF_FFFF
    return word - (1 << 32) if word & 0x8000_0000 else word


# ------------------------------------------------------------------------------ driver


class SeizureAccel:
    """One loaded overlay. Not thread-safe: one call at a time.

    ``bitfile`` is the overlay's ``.bit``; its ``.hwh`` and ``.json`` sit beside it with the
    same base name. ``n_channels`` is the channel count of every window and profile.
    """

    def __init__(
        self,
        bitfile: str | Path,
        n_channels: int,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        import pynq  # only on the board (R11); the host tests stand in for it

        self.bitfile = str(bitfile)
        self.n_channels = int(n_channels)
        self.timeout_s = float(timeout_s)
        self.params = read_overlay_params(self.bitfile)
        problems = check_overlay_params(self.params, self.n_channels)
        if problems:
            raise OverlayMismatch(f"{self.bitfile} does not match: " + "; ".join(problems))
        self.arch_id = int(self.params["ARCH_ID"])
        self.shapes = layer_shapes(self.arch_id)
        self.overlay = pynq.Overlay(self.bitfile)
        self.dma = getattr(self.overlay, DMA_CELL)
        self.ip = getattr(self.overlay, ACCEL_CELL)
        self.offsets = register_offsets(self.ip.register_map)
        in_words = max(self.n_channels * WINDOW // 2, int(self.params["BLOB_MAX_WORDS"]))
        out_words = max(output_words(m, self.n_channels, self.arch_id) for m in MODES)
        self._in = pynq.allocate(shape=(in_words,), dtype=np.uint32)
        self._out = pynq.allocate(shape=(out_words,), dtype=np.uint32)
        self._reset_next = False
        #: ``alert_thresh`` (H1) of every call; :meth:`load_profile` sets it.
        self.alert_thresh = 0
        #: Header of the last profile loaded: ``profile_id``, ``n_channels``,
        #: ``default_alert_thresh``.
        self.profile: dict[str, int] | None = None
        #: The last call: mode, flags, words received, ``score`` and ``cycles_compute``
        #: when it scored a window, and the time it took.
        self.last: dict[str, Any] = {}
        self._probe()

    # ----------------------------------------------------------------------- public

    def load_profile(self, blob: bytes, *, alert_thresh: int | None = None) -> None:
        """Mode 0: send a profile blob (H4). The accelerator checks it and switches to it
        only if every check passes; otherwise :class:`ProfileError` with its code, and the
        previous profile stays active. ``alert_thresh`` defaults to the blob's suggestion."""
        data = bytes(blob)
        if len(data) % 4 or not data:
            raise ValueError(f"a blob is whole 32-bit words, got {len(data)} bytes")
        words = np.frombuffer(data, dtype="<u4")
        if words.size > self._in.size:
            raise ValueError(f"the blob has {words.size} words; the buffer holds {self._in.size}")
        if words.size > 4 and int(words[4]) != self.n_channels:
            raise ValueError(
                f"the blob is for {int(words[4])} channels, this driver {self.n_channels}"
            )
        self._in[: words.size] = words
        out, status = self._call(LOAD_PROFILE, 0, int(words.size))
        if int(out[-1]) != status:
            raise AccelError(
                f"LOAD_PROFILE sent status 0x{int(out[-1]):08X}, the register 0x{status:08X}"
            )
        header = [int(w) for w in words[:9]]
        self.profile = {
            "profile_id": header[3],
            "n_channels": header[4],
            "default_alert_thresh": _int32(header[8]),
        }
        self.alert_thresh = (
            self.profile["default_alert_thresh"] if alert_thresh is None else int(alert_thresh)
        )

    def reset_filter(self) -> None:
        """Set ``RESET_FILTER`` on the next window call, which zeroes the filter first."""
        self._reset_next = True

    def infer(self, raw: np.ndarray, *, reset: bool = False, bypass: bool = False) -> int:
        """Mode 1: one window's ``score``."""
        out = self._window(INFER, raw, reset, bypass)
        return self._scored(out[0], int(out[1]))

    def features(self, raw: np.ndarray, *, reset: bool = False, bypass: bool = False) -> np.ndarray:
        """Mode 2: the head vector ``g``, uint8 ``(32,)``; the score is in :attr:`last`."""
        out = self._window(FEATURES, raw, reset, bypass)
        n = -(-HEAD_CHANNELS // 4)
        self._scored(out[n], int(out[n + 1]))
        return out[:n].view("u1")[:HEAD_CHANNELS].copy()

    def debug_tap(
        self, raw: np.ndarray, *, reset: bool = False, bypass: bool = False
    ) -> np.ndarray:
        """Mode 3: the CNN input ``x8``, int8 ``(n_channels, 512)``; the score is in
        :attr:`last`."""
        out = self._window(DEBUG_TAP, raw, reset, bypass)
        self._scored(out[-1], None)
        n = self.n_channels * WINDOW // 4
        return out[:n].view("i1").reshape(WINDOW, self.n_channels).T.copy()

    def debug_layers(
        self, raw: np.ndarray, *, reset: bool = False, bypass: bool = False
    ) -> dict[str, Any]:
        """Mode 4: ``conv1``, ``conv2`` and ``conv3`` (pooled, uint8 ``(channels,
        length)``), ``g`` and ``score``."""
        out = self._window(DEBUG_LAYERS, raw, reset, bypass)
        result: dict[str, Any] = {}
        pos = 0
        for key, shape in self.shapes.items():
            size = int(np.prod(shape))
            words = -(-size // 4)
            result[key] = out[pos : pos + words].view("u1")[:size].reshape(shape).copy()
            pos += words
        result["score"] = self._scored(out[pos], None)
        return result

    def filter_only(
        self, raw: np.ndarray, *, reset: bool = False, bypass: bool = False
    ) -> np.ndarray:
        """Mode 5: the filtered window ``y16``, int16 ``(n_channels, 512)``."""
        out = self._window(FILTER_ONLY, raw, reset, bypass)
        return out.view("<i2").reshape(WINDOW, self.n_channels).T.copy()

    def status(self) -> dict[str, Any]:
        """The output registers: the decoded ``status``, ``score``, both cycle counts,
        ``profile_id`` and ``hw_version``."""
        regs = {name: self.ip.read(self.offsets[name]) for name in H1_OUTPUTS}
        out = decode_status(int(regs["status"]))
        out["score"] = _int32(int(regs["score"]))
        for name in ("cycles_compute", "cycles_total", "profile_id", "hw_version"):
            out[name] = int(regs[name])
        return out

    def registers(self) -> dict[str, int]:
        """Every accelerator register by name, then the DMA's (for :class:`AccelTimeout`).
        Reading ``CTRL`` clears its ``ap_done`` bit."""
        regs = {name: int(self.ip.read(offset)) for name, offset in self.offsets.items()}
        regs.update({name: int(self.dma.read(offset)) for name, offset in DMA_REGISTERS.items()})
        return regs

    def close(self) -> None:
        """Free the DMA buffers."""
        for buf in (self._in, self._out):
            free = getattr(buf, "freebuffer", None)
            if free is not None:
                free()

    def __enter__(self) -> SeizureAccel:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---------------------------------------------------------------------- calls

    def _probe(self) -> None:
        """Mode 7 (error 8, reads nothing): checks the DMA path and ``hw_version``."""
        try:
            self._call(PROBE_MODE, 0, 0)
        except AccelError as exc:
            if exc.code != ERR_BAD_MODE:
                raise
        else:
            raise OverlayMismatch(f"mode {PROBE_MODE} succeeded; H2 makes it error 8")
        version = int(self.ip.read(self.offsets["hw_version"]))
        if version != HW_VERSION:
            raise OverlayMismatch(
                f"the accelerator reports hw_version 0x{version:08X}, the driver expects "
                f"0x{HW_VERSION:08X}"
            )

    def _window(self, mode: int, raw: np.ndarray, reset: bool, bypass: bool) -> np.ndarray:
        x = np.asarray(raw)
        if x.shape != (self.n_channels, WINDOW):
            raise ValueError(f"a window is ({self.n_channels}, {WINDOW}), got {x.shape}")
        if x.dtype != np.int16:
            raise TypeError(f"a window holds int16 samples, got {x.dtype}")
        n = self.n_channels * WINDOW // 2
        # H3: time-major, channel-minor, two samples per little-endian word.
        self._in[:n] = np.ascontiguousarray(x.T, dtype="<i2").reshape(-1).view("<u4")
        flags = (RESET_FILTER if reset or self._reset_next else 0) | (
            BYPASS_FILTER if bypass else 0
        )
        out, _ = self._call(mode, flags, n)
        self._reset_next = False
        return out

    def _scored(self, score_word: Any, cycles: int | None) -> int:
        score = _int32(int(score_word))
        self.last["score"] = score
        if cycles is not None:
            self.last["cycles_compute"] = cycles
        return score

    def _call(self, mode: int, flags: int, n_in: int) -> tuple[np.ndarray, int]:
        """One transaction: returns the output words and the ``status`` register, or
        raises :class:`AccelError` (with the H6 code) or :class:`AccelTimeout`."""
        n_out = 1 if mode == PROBE_MODE else output_words(mode, self.n_channels, self.arch_id)
        ip, off = self.ip, self.offsets
        send, recv = self.dma.sendchannel, self.dma.recvchannel
        began = time.perf_counter_ns()
        ip.write(off["mode"], mode)
        ip.write(off["flags"], flags)
        ip.write(off["n_channels"], self.n_channels)
        ip.write(off["alert_thresh"], self.alert_thresh & 0xFFFF_FFFF)
        self._out.flush()
        recv.transfer(self._out, nbytes=4 * n_out)
        if n_in:
            self._in.flush()
            send.transfer(self._in, nbytes=4 * n_in)
        ip.write(off[CTRL], AP_START)
        deadline = time.monotonic() + self.timeout_s
        channels = [("receive", recv)] + ([("send", send)] if n_in else [])
        for name, channel in channels:
            self._poll(lambda c=channel: c.idle or c.error, deadline, f"the DMA {name}", mode)
            if channel.error:
                raise AccelError(
                    f"{MODES.get(mode, mode)}: the DMA {name} channel reports an error; "
                    f"registers: {self.registers()}",
                    None,
                    mode,
                )
            channel.wait()  # returns at once now; records the bytes moved
        self._poll(lambda: ip.read(off[CTRL]) & AP_DONE, deadline, "ap_done", mode)
        self._out.invalidate()
        status = int(ip.read(off["status"]))
        received = int(recv.transferred) // 4
        self.last = {
            "mode": mode,
            "flags": flags,
            "words": received,
            "elapsed_ns": time.perf_counter_ns() - began,
        }
        decoded = decode_status(status)
        if decoded["failed"]:
            cls = ProfileError if mode == LOAD_PROFILE else AccelError
            raise cls(
                f"{MODES.get(mode, f'mode {mode}')} failed: error {decoded['error']} "
                f"({decoded['error_name']}), {received} word(s) received",
                decoded["error"],
                mode,
            )
        if received != n_out:
            raise AccelError(f"{MODES[mode]} sent {received} words, H2 says {n_out}", None, mode)
        return np.asarray(self._out[:n_out]).copy(), status

    def _poll(self, ready: Callable[[], Any], deadline: float, what: str, mode: int) -> None:
        while not ready():
            if time.monotonic() > deadline:
                raise AccelTimeout(
                    f"{MODES.get(mode, f'mode {mode}')}: {what} not done within "
                    f"{self.timeout_s * 1000:g} ms",
                    self.registers(),
                    mode,
                )
