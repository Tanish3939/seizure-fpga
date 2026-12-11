"""The board driver (SPEC.md, Task 9.2) against a stand-in for PYNQ (``conftest.py``).

The stand-in models the accelerator with the golden model, so these tests check what the
driver adds: register offsets from the register map, H3 packing and H2 unpacking with
NumPy views, the call sequence, flags, errors, timeouts and the checks on construction.
The first run on the board itself is Phase 9's gate.
"""

from __future__ import annotations

import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pytest

from board._golden.arch import HW_VERSION
from board.driver import seizure_accel as sa
from board.driver.seizure_accel import (
    AccelError,
    AccelTimeout,
    OverlayMismatch,
    ProfileError,
    SeizureAccel,
)

N_CH = 8


def blob_of(sample_set) -> bytes:
    from seizure.golden.blob import pack

    return pack(sample_set.profile)


@pytest.fixture
def accel(board, overlay: Path, sample_set) -> SeizureAccel:
    acc = SeizureAccel(overlay, N_CH)
    acc.load_profile(blob_of(sample_set))
    return acc


def test_construction_downloads_probes_and_reads_offsets(board, overlay: Path) -> None:
    acc = SeizureAccel(overlay, N_CH)
    assert board.downloads == [str(overlay)]
    assert [c.mode for c in board.calls] == [sa.PROBE_MODE]
    assert board.calls[0].words_in == 0 and board.calls[0].error == 8
    assert acc.offsets == {k: board.offsets[k] for k in ("CTRL", *sa.H1_ARGS)}
    status = acc.status()
    assert status["hw_version"] == HW_VERSION
    assert status["error"] == 8 and not status["profile_loaded"]
    assert acc.arch_id == 1
    assert acc.shapes == {"conv1": (16, 128), "conv2": (32, 32), "conv3": (32, 32), "g": (32,)}


@pytest.mark.parametrize(
    "mode, words", [(1, 2), (2, 10), (3, 8 * 128 + 1), (4, 1033), (5, 8 * 256), (0, 1)]
)
def test_output_words_follow_h2(mode: int, words: int) -> None:
    assert sa.output_words(mode, N_CH, 1) == words


def test_every_mode_is_exact_on_the_sample_set(accel: SeizureAccel, sample_set) -> None:
    vs = sample_set
    n = vs.samples.shape[0]
    flags = vs.flags
    for i in range(n):
        reset = bool(flags[i] & 1) or i == 0
        assert accel.infer(vs.samples[i], reset=reset, bypass=bool(flags[i] & 2)) == vs.score[i]
        assert accel.last["cycles_compute"] == 27_700
    for i in range(n):
        x8 = accel.debug_tap(vs.samples[i], reset=i == 0)
        assert x8.dtype == np.int8 and np.array_equal(x8, vs.x8[i])
        assert accel.last["score"] == vs.score[i]
    for i in range(n):
        layers = accel.debug_layers(vs.samples[i], reset=i == 0)
        for key in ("conv1", "conv2", "conv3", "g"):
            assert layers[key].dtype == np.uint8
            assert np.array_equal(layers[key], vs.layers[key][i]), key
        assert layers["score"] == vs.score[i]
    for i in range(n):
        y16 = accel.filter_only(vs.samples[i], reset=i == 0)
        assert y16.dtype == np.int16 and np.array_equal(y16, vs.y16[i])
    for i in range(n):
        g = accel.features(vs.samples[i], reset=i == 0)
        assert np.array_equal(g, vs.layers["g"][i]) and accel.last["score"] == vs.score[i]


def test_offsets_come_from_the_register_map(
    monkeypatch: pytest.MonkeyPatch, fakes, overlay_params, overlay: Path, sample_set
) -> None:
    """Shuffled offsets: nothing about them is hard-coded (H1)."""
    names = [n for n in fakes.OFFSETS if n != "CTRL"]
    moved = dict(zip(names, reversed([fakes.OFFSETS[n] + 0x100 for n in names]), strict=True))
    fake = fakes.FakeBoard(overlay_params, {"CTRL": 0x00, **moved})
    monkeypatch.setitem(sys.modules, "pynq", fakes.make_pynq(fake))
    acc = SeizureAccel(overlay, N_CH)
    acc.load_profile(blob_of(sample_set))
    assert acc.infer(sample_set.samples[0], reset=True) == sample_set.score[0]
    assert acc.offsets["score"] == moved["score"]


def test_register_names_match_without_case(fakes, overlay_params, monkeypatch, overlay) -> None:
    upper = {name.upper(): offset for name, offset in fakes.OFFSETS.items()}
    fake = fakes.FakeBoard(overlay_params, upper)
    monkeypatch.setitem(sys.modules, "pynq", fakes.make_pynq(fake))
    assert SeizureAccel(overlay, N_CH).offsets["mode"] == fakes.OFFSETS["mode"]


def test_refuses_a_register_map_without_an_argument(
    fakes, overlay_params, monkeypatch, overlay
) -> None:
    kept = {k: v for k, v in fakes.OFFSETS.items() if k != "cycles_total"}
    monkeypatch.setitem(sys.modules, "pynq", fakes.make_pynq(fakes.FakeBoard(overlay_params, kept)))
    with pytest.raises(OverlayMismatch, match="cycles_total"):
        SeizureAccel(overlay, N_CH)


def test_refuses_another_hw_version(board, overlay: Path) -> None:
    board.hw_version = 0x0002_0000
    with pytest.raises(OverlayMismatch, match="0x00020000"):
        SeizureAccel(overlay, N_CH)


def test_refuses_an_ip_that_accepts_mode_7(board, overlay: Path, monkeypatch) -> None:
    original = board._execute
    monkeypatch.setattr(board, "_execute", lambda m, *a: ([0], 0, 0) if m == 7 else original(m, *a))
    with pytest.raises(OverlayMismatch, match="mode 7"):
        SeizureAccel(overlay, N_CH)


@pytest.mark.parametrize(
    "change, match",
    [
        ({"HW_VERSION": 0x0001_0001}, "HW_VERSION"),
        ({"WIN": 1024}, "WIN"),
        ({"ARCH_ID": 7}, "ARCH_ID 7"),
        ({"ARCH_ID": 0}, "L3_K"),  # v0's conv3 has k = 3: the layer table differs
        ({"L2_COUT": 64}, "L2_COUT"),
        ({"BLOB_MAX_WORDS": 100}, "BLOB_MAX_WORDS"),
        ({"MAX_CH": 4}, "channels"),
        ({"L1_LOUT": None}, "no integer L1_LOUT"),
    ],
)
def test_refuses_overlay_parameters_that_differ(
    board, fakes, tmp_path: Path, overlay_params, change, match
) -> None:
    params = {**overlay_params, **change}
    bit = fakes.write_overlay(tmp_path / "other", params)
    with pytest.raises(OverlayMismatch, match=match):
        SeizureAccel(bit, N_CH)
    assert board.downloads == []  # refused before the bitstream is touched


def test_refuses_an_overlay_without_its_json(board, overlay: Path) -> None:
    overlay.with_suffix(".json").unlink()
    with pytest.raises(OverlayMismatch, match="seizure_accel.json"):
        SeizureAccel(overlay, N_CH)


def test_refuses_a_channel_count_the_contract_lacks(board, overlay: Path) -> None:
    with pytest.raises(OverlayMismatch, match="3 channels"):
        SeizureAccel(overlay, 3)


def test_infer_before_load_is_error_7(board, overlay: Path, sample_set) -> None:
    acc = SeizureAccel(overlay, N_CH)
    with pytest.raises(AccelError) as info:
        acc.infer(sample_set.samples[0], reset=True)
    assert info.value.code == 7 and not isinstance(info.value, ProfileError)
    assert board.calls[-1].words_in == N_CH * 256  # the window was read to TLAST (D77)
    with pytest.raises(AccelError) as info:
        acc.filter_only(sample_set.samples[0])
    assert info.value.code == 7


def test_a_corrupted_blob_is_error_6_and_keeps_the_profile(accel: SeizureAccel, sample_set) -> None:
    words = np.frombuffer(blob_of(sample_set), dtype="<u4").copy()
    words[100] ^= 0x00FF_0000
    with pytest.raises(ProfileError) as info:
        accel.load_profile(words.tobytes())
    assert info.value.code == 6
    status = accel.status()
    assert status["profile_loaded"] and status["profile_id"] == sample_set.profile.profile_id
    assert status["failed"] and status["error_name"] == "CRC failure"
    assert accel.infer(sample_set.samples[0], reset=True) == sample_set.score[0]
    assert not accel.status()["failed"]


def test_load_sets_alert_thresh_from_the_blob(accel: SeizureAccel, sample_set) -> None:
    thr = sample_set.profile.default_alert_thresh
    assert accel.alert_thresh == thr
    assert accel.profile == {
        "profile_id": sample_set.profile.profile_id,
        "n_channels": N_CH,
        "default_alert_thresh": thr,
    }
    score = accel.infer(sample_set.samples[0], reset=True)
    assert accel.status()["alert"] == (score > thr)
    accel.load_profile(blob_of(sample_set), alert_thresh=score - 1)
    assert accel.status()["alert"] is False  # a load clears it (D77)
    accel.infer(sample_set.samples[0], reset=True)
    assert accel.status()["alert"] is True


def test_reset_filter_applies_to_the_next_call_only(accel: SeizureAccel, board, sample_set) -> None:
    w = sample_set.samples[0]
    accel.infer(w)
    accel.reset_filter()
    accel.infer(w)
    accel.infer(w, bypass=True)
    assert [c.flags for c in board.calls[-3:]] == [0, 1, 2]


def test_a_failed_call_keeps_a_pending_reset(board, overlay: Path, sample_set) -> None:
    acc = SeizureAccel(overlay, N_CH)
    acc.reset_filter()
    with pytest.raises(AccelError):
        acc.infer(sample_set.samples[0])
    acc.load_profile(blob_of(sample_set))
    assert acc.infer(sample_set.samples[0]) == sample_set.score[0]
    assert board.calls[-1].flags == 1


def test_windows_are_checked(accel: SeizureAccel, sample_set) -> None:
    w = sample_set.samples[0]
    with pytest.raises(ValueError, match=r"\(8, 512\)"):
        accel.infer(w[:4])
    with pytest.raises(TypeError, match="int16"):
        accel.infer(w.astype(np.int32))
    four = np.frombuffer(blob_of(sample_set), dtype="<u4").copy()
    four[4] = 4
    with pytest.raises(ValueError, match="4 channels"):
        accel.load_profile(four.tobytes())
    with pytest.raises(ValueError, match="whole 32-bit words"):
        accel.load_profile(b"\x00\x01\x02")


def test_a_hang_times_out_with_a_register_dump(accel: SeizureAccel, board, sample_set) -> None:
    board.hang = True
    began = time.monotonic()
    with pytest.raises(AccelTimeout) as info:
        accel.infer(sample_set.samples[0])
    elapsed = time.monotonic() - began
    assert 0.05 <= elapsed < 2.0
    regs = info.value.registers
    assert {"CTRL", "status", "S2MM_DMASR", "MM2S_DMASR", "S2MM_LENGTH"} <= set(regs)
    assert regs["S2MM_DMASR"] & 0x2 == 0  # the receive channel never went idle
    assert "S2MM_DMASR=0x00000000" in str(info.value)


def test_extra_output_words_are_an_error(accel: SeizureAccel, board, sample_set) -> None:
    board.extra_word = True  # 3 words for INFER: more than the receive length allows
    with pytest.raises(AccelError, match="error"):
        accel.infer(sample_set.samples[0], reset=True)


def test_a_short_answer_is_an_error(accel: SeizureAccel, board, sample_set, monkeypatch) -> None:
    original = board._execute
    monkeypatch.setattr(board, "_execute", lambda *a: (lambda o: (o[0][:1], *o[1:]))(original(*a)))
    with pytest.raises(AccelError, match="sent 1 words, H2 says 2"):
        accel.infer(sample_set.samples[0], reset=True)


def test_each_call_flushes_and_invalidates(accel: SeizureAccel, board, sample_set) -> None:
    inbuf, outbuf = board.buffers
    before = (inbuf.flushes, outbuf.flushes, outbuf.invalidates)
    accel.infer(sample_set.samples[0], reset=True)
    assert (inbuf.flushes, outbuf.flushes, outbuf.invalidates) == tuple(b + 1 for b in before)
    accel.close()
    assert inbuf.freed and outbuf.freed


def test_buffers_are_allocated_once_for_the_largest_transfer(accel: SeizureAccel, board) -> None:
    inbuf, outbuf = board.buffers
    assert inbuf.dtype == np.uint32 and outbuf.dtype == np.uint32
    assert inbuf.size == max(N_CH * 256, accel.params["BLOB_MAX_WORDS"])
    assert outbuf.size == N_CH * 256  # FILTER_ONLY's window is the largest output


def test_a_negative_alert_threshold_is_written_as_a_word(
    accel: SeizureAccel, board, sample_set
) -> None:
    accel.alert_thresh = -5
    accel.infer(sample_set.samples[0], reset=True)
    assert board.regs["alert_thresh"] == 0xFFFF_FFFB


def test_profile_swap_keeps_the_filter_running(accel: SeizureAccel, sample_set) -> None:
    """A derived profile (FC bias 1 + 1000) scores 1000 higher on the same windows."""
    words = np.frombuffer(blob_of(sample_set), dtype="<u4").copy()
    words[-2] = (int(words[-2]) + 1000) & 0xFFFF_FFFF
    words[3] ^= 0x8000_0000
    words[-1] = zlib.crc32(words[:-1].tobytes())
    accel.infer(sample_set.samples[0], reset=True)
    accel.load_profile(words.tobytes())
    assert accel.status()["profile_id"] == int(words[3])
    assert accel.infer(sample_set.samples[1]) == sample_set.score[1] + 1000


def test_the_overlay_json_is_the_header_as_json(overlay_params) -> None:
    header = (Path(__file__).resolve().parents[2] / "hw/hls/include/accel_params.h").read_text()
    for key in sa.PARAM_KEYS:
        value = overlay_params[key]
        text = f"0x{value:08X}" if key == "HW_VERSION" else str(value)
        assert f"#define {key} {text}\n" in header, key
    assert json.loads(json.dumps(overlay_params)) == overlay_params
