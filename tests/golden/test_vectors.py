"""Tests for seizure.golden.vectors: the accelerator model over calls and the set files."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from seizure.golden.blob import pack
from seizure.golden.cnn_int import infer_batch
from seizure.golden.filter_fixed import filter_fast, to_x8, to_y16
from seizure.golden.fixed import bytes_to_words, unpack_int8_words
from seizure.golden.vectors import (
    FILES,
    FLAG_BYPASS_FILTER,
    FLAG_RESET_FILTER,
    LAYER_KEYS,
    VectorSetError,
    check_set,
    digest,
    layer_words,
    pack_samples,
    pack_x8,
    read_set,
    run_windows,
    write_set,
)


def _signal(rng: np.random.Generator, n: int, n_ch: int = 4) -> np.ndarray:
    return rng.integers(-3000, 3000, (n, n_ch, 512)).astype(np.int16)


def test_consecutive_windows_filter_as_one_signal(make_profile) -> None:
    rng = np.random.default_rng(1)
    p = make_profile(rng)
    x = _signal(rng, 4)
    flags = np.array([FLAG_RESET_FILTER, 0, 0, 0])
    out, state = run_windows(p, x, flags)
    y, end = filter_fast(np.concatenate(list(x), axis=1), p.filter_coeffs)
    y16 = to_y16(y)
    expected = np.stack([y16[:, i * 512 : (i + 1) * 512] for i in range(4)])
    assert np.array_equal(out.y16, expected)
    assert np.array_equal(state, end)
    assert np.array_equal(out.x8, to_x8(expected, p.input_shift))
    cnn = infer_batch(p, out.x8)
    assert np.array_equal(out.score, cnn["score"])
    assert all(np.array_equal(out.layers[k], cnn[k]) for k in LAYER_KEYS)


def test_state_carries_between_calls(make_profile) -> None:
    rng = np.random.default_rng(2)
    p = make_profile(rng)
    x = _signal(rng, 3)
    whole, _ = run_windows(p, x, [FLAG_RESET_FILTER, 0, 0])
    first, state = run_windows(p, x[:1], [FLAG_RESET_FILTER])
    rest, _ = run_windows(p, x[1:], [0, 0], state=state)
    assert np.array_equal(whole.y16, np.concatenate([first.y16, rest.y16]))
    assert np.array_equal(whole.score, np.concatenate([first.score, rest.score]))


def test_reset_in_mid_sequence_starts_afresh(make_profile) -> None:
    rng = np.random.default_rng(3)
    p = make_profile(rng)
    x = _signal(rng, 4)
    out, _ = run_windows(p, x, [FLAG_RESET_FILTER, 0, FLAG_RESET_FILTER, 0])
    fresh, _ = run_windows(p, x[2:], [FLAG_RESET_FILTER, 0])
    assert np.array_equal(out.y16[2:], fresh.y16)
    carried, _ = run_windows(p, x, [FLAG_RESET_FILTER, 0, 0, 0])
    assert not np.array_equal(carried.y16[2], fresh.y16[0])  # the reset mattered


def test_bypass_skips_the_filter_and_keeps_its_state(make_profile) -> None:
    rng = np.random.default_rng(4)
    p = make_profile(rng)
    x = _signal(rng, 3)
    y16_in = rng.integers(-32768, 32768, (4, 512)).astype(np.int16)
    mixed = np.stack([x[0], y16_in, x[1]])
    out, _ = run_windows(p, mixed, [FLAG_RESET_FILTER, FLAG_BYPASS_FILTER, 0])
    assert np.array_equal(out.y16[1], y16_in)
    assert np.array_equal(out.x8[1], to_x8(y16_in, p.input_shift))
    plain, _ = run_windows(p, x[:2], [FLAG_RESET_FILTER, 0])
    assert np.array_equal(out.y16[2], plain.y16[1])  # filtered as if window 1 never came
    # Reset and bypass together: the bypassed window passes, and the state is zero after.
    both, _ = run_windows(p, mixed, [0, FLAG_RESET_FILTER | FLAG_BYPASS_FILTER, 0])
    alone, _ = run_windows(p, x[1:2], [FLAG_RESET_FILTER])
    assert np.array_equal(both.y16[2], alone.y16[0])


def test_window_checks(make_profile) -> None:
    rng = np.random.default_rng(5)
    p = make_profile(rng)
    x = _signal(rng, 2)
    with pytest.raises(ValueError, match="bits"):
        run_windows(p, x, [4, 0])
    with pytest.raises(ValueError, match="one integer per window"):
        run_windows(p, x, [0])
    with pytest.raises(TypeError, match="int16"):
        run_windows(p, x.astype(np.int32), [0, 0])
    with pytest.raises(ValueError, match="channels"):
        run_windows(p, _signal(rng, 2, 8), [0, 0])


def test_stream_packing_is_time_major_channel_minor() -> None:
    x = np.arange(2 * 4 * 512, dtype=np.int64).reshape(2, 4, 512) % 30000 - 15000
    words = pack_samples(x.astype(np.int16))
    assert words.size == 2 * 4 * 512 // 2
    first = int(words[0])
    assert first & 0xFFFF == x[0, 0, 0] & 0xFFFF  # t = 0, channel 0 in bits 15:0
    assert first >> 16 == x[0, 1, 0] & 0xFFFF  # t = 0, channel 1 in bits 31:16
    assert int(words[2]) & 0xFFFF == x[0, 0, 1] & 0xFFFF  # t = 1 after all 4 channels
    assert int(words[1024]) & 0xFFFF == x[1, 0, 0] & 0xFFFF  # the next window
    x8 = (np.arange(4 * 512).reshape(1, 4, 512) % 200 - 100).astype(np.int8)
    w8 = pack_x8(x8)
    assert w8.size == 512
    assert [(int(w8[0]) >> s) & 0xFF for s in (0, 8, 16, 24)] == [
        int(v) & 0xFF for v in x8[0, :, 0]
    ]


def test_layer_words_are_channel_major(make_profile) -> None:
    rng = np.random.default_rng(6)
    p = make_profile(rng)
    out, _ = run_windows(p, _signal(rng, 2), [FLAG_RESET_FILTER, 0])
    words = layer_words(out.layers, 1)
    assert words.size == 512 + 256 + 256 + 8  # 2,048 + 1,024 + 1,024 + 32 bytes (H2)
    conv1 = unpack_int8_words(words[:512], 16 * 128, signed=False).reshape(16, 128)
    assert np.array_equal(conv1, out.layers["conv1"][1])
    assert [(int(words[0]) >> s) & 0xFF for s in (0, 8, 16, 24)] == list(
        out.layers["conv1"][1][0, :4]
    )
    g = unpack_int8_words(words[-8:], 32, signed=False)
    assert np.array_equal(g, out.layers["g"][1])


def test_a_set_round_trips_and_checks(make_profile, tmp_path) -> None:
    rng = np.random.default_rng(7)
    p = make_profile(rng, 1, 8, alert=-5)
    x = _signal(rng, 3, 8)
    flags = [FLAG_RESET_FILTER, 0, 0]
    meta = write_set(tmp_path / "s1", p, x, flags, description="test", source={"kind": "test"})
    assert sorted(meta["files"]) == sorted(FILES)
    assert meta["windows"] == 3 and meta["n_channels"] == 8 and meta["arch_id"] == 1
    assert meta["words_per_window"] == {
        "input": 2048,
        "expected_y16": 2048,
        "expected_x8": 1024,
        "expected_layers": 1032,
        "expected_score": 1,
    }
    assert json.loads((tmp_path / "s1" / "meta.json").read_text()) == meta
    assert (tmp_path / "s1" / "profile.bin").read_bytes() == pack(p)
    vs = read_set(tmp_path / "s1")
    expected, _ = run_windows(p, x, flags)
    assert vs.profile == p
    assert np.array_equal(vs.samples, x) and vs.flags.tolist() == flags
    assert np.array_equal(vs.y16, expected.y16) and np.array_equal(vs.x8, expected.x8)
    assert all(np.array_equal(vs.layers[k], expected.layers[k]) for k in LAYER_KEYS)
    assert np.array_equal(vs.score, expected.score)
    score_words = bytes_to_words((tmp_path / "s1" / "expected_score.bin").read_bytes())
    assert score_words.size == 3
    assert check_set(tmp_path / "s1") == []


def test_tampering_is_caught(make_profile, tmp_path) -> None:
    rng = np.random.default_rng(8)
    p = make_profile(rng)
    x = _signal(rng, 2)
    write_set(tmp_path / "s", p, x, [FLAG_RESET_FILTER, 0], description="", source={})
    path = tmp_path / "s" / "expected_score.bin"
    data = bytearray(path.read_bytes())
    data[0] ^= 1
    path.write_bytes(bytes(data))
    with pytest.raises(VectorSetError, match="SHA-256"):
        read_set(tmp_path / "s")
    # A consistent but wrong set (meta updated with the bad file) fails the recomputation.
    meta = json.loads((tmp_path / "s" / "meta.json").read_text())
    meta["files"]["expected_score.bin"]["sha256"] = hashlib.sha256(bytes(data)).hexdigest()
    (tmp_path / "s" / "meta.json").write_text(json.dumps(meta))
    assert check_set(tmp_path / "s") == ["expected_score.bin"]


def test_sets_are_written_deterministically(make_profile, tmp_path) -> None:
    rng = np.random.default_rng(9)
    p = make_profile(rng)
    x = _signal(rng, 2)
    a = write_set(tmp_path / "a" / "set", p, x, [1, 0], description="d", source={})
    b = write_set(tmp_path / "b" / "set", p, x, [1, 0], description="d", source={})
    for name in (*FILES, "meta.json"):
        assert (tmp_path / "a" / "set" / name).read_bytes() == (
            tmp_path / "b" / "set" / name
        ).read_bytes()
    assert digest([a]) == digest([b])
    other = write_set(tmp_path / "c" / "set", p, x, [1, 1], description="d", source={})
    assert digest([other]) != digest([a])
    assert digest([a, other]) == digest([other, a])
