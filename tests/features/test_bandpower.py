"""Tests for seizure.features.bandpower (Task 2.5), against a hand-written Welch (R13)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from seizure.data.timeline import Segment, Timeline
from seizure.data.windows import EVAL_DTYPE, TRAIN_DTYPE
from seizure.features.bandpower import (
    BANDS_HZ,
    POWER_FLOOR,
    WELCH_NPERSEG,
    band_power,
    case_features,
    n_features,
)

FS = 256.0
WINDOW = 512


def ref_band_power(window: np.ndarray, fs: float) -> list[float]:
    """Log band power of one channel's window, with Welch written out by hand."""
    x = window.astype(np.float64) - window.mean()
    n = WELCH_NPERSEG
    taper = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)  # periodic Hann
    scale = 1.0 / (fs * np.sum(taper**2))
    spectra = []
    for start in range(0, x.size - n + 1, n // 2):
        seg = x[start : start + n]
        seg = seg - seg.mean()
        power = np.abs(np.fft.rfft(seg * taper)) ** 2 * scale
        power[1:-1] *= 2  # one-sided; n is even, so the last bin is Nyquist
        spectra.append(power)
    psd = np.mean(spectra, axis=0)
    freqs = np.arange(psd.size) * fs / n
    out = []
    for lo, hi in BANDS_HZ:
        total = sum(p for f, p in zip(freqs, psd, strict=True) if lo <= f < hi) * (fs / n)
        out.append(math.log(max(total, POWER_FLOOR)))
    return out


def test_band_power_matches_the_hand_written_welch(rng: np.random.Generator) -> None:
    windows = rng.normal(scale=40.0, size=(6, 4, WINDOW)) + rng.normal(size=(6, 4, 1)) * 100
    windows = np.round(windows).astype(np.int16)
    features = band_power(windows, FS)
    assert features.shape == (6, n_features(4)) == (6, 20)
    for i in range(6):
        expected = [v for c in range(4) for v in ref_band_power(windows[i, c], FS)]
        assert features[i] == pytest.approx(expected, rel=1e-10)


def test_a_sine_puts_its_power_in_its_band() -> None:
    t = np.arange(WINDOW) / FS
    amplitude = 100.0
    window = (amplitude * np.sin(2 * np.pi * 10.0 * t))[None, None, :]
    power = np.exp(band_power(window, FS)[0])
    alpha = [lo for lo, _ in BANDS_HZ].index(8.0)
    assert power[alpha] == pytest.approx(amplitude**2 / 2, rel=0.01)
    assert power[alpha] > 1e6 * np.delete(power, alpha).max()


def test_features_ignore_the_window_mean(rng: np.random.Generator) -> None:
    windows = rng.normal(size=(3, 2, WINDOW))
    assert np.allclose(band_power(windows + 1000.0, FS), band_power(windows, FS), atol=1e-6)


def test_a_flat_channel_gives_the_floor(rng: np.random.Generator) -> None:
    windows = np.zeros((1, 2, WINDOW))
    windows[0, 1] = rng.normal(scale=10.0, size=WINDOW)  # broadband: every band has power
    features = band_power(windows, FS)
    assert np.all(features[0, :5] == math.log(POWER_FLOOR))
    assert np.all(features[0, 5:] > math.log(POWER_FLOOR))


def test_features_run_channel_by_channel(rng: np.random.Generator) -> None:
    windows = rng.normal(size=(2, 3, WINDOW))
    together = band_power(windows, FS)
    for c in range(3):
        alone = band_power(windows[:, c : c + 1], FS)
        assert np.array_equal(together[:, c * 5 : c * 5 + 5], alone)


def test_band_power_checks_its_input() -> None:
    with pytest.raises(ValueError, match="shaped"):
        band_power(np.zeros((4, WINDOW)), FS)
    with pytest.raises(ValueError, match="no frequency bin"):
        band_power(np.zeros((1, 1, 8)), FS)


def test_case_features_read_the_raw_caches(tmp_path: Path, rng: np.random.Generator) -> None:
    channels = ("FP1-F7", "F7-T7")
    lengths = [WINDOW * 6, WINDOW * 3 + 100]
    segments = tuple(
        Segment(f"chb90_0{i}.edf", 3600.0 * i, n, True, "2000-01-01T00:00:00")
        for i, n in enumerate(lengths)
    )
    timeline = Timeline("chb90", FS, channels, "2000-01-01T00:00:00", 0.25, segments, (), ())
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    raw = []
    for i, n in enumerate(lengths):
        data = np.round(rng.normal(scale=200.0, size=(2, n))).astype(np.int16)
        np.save(timeline.cache_path(raw_dir, i), data)
        raw.append(data)
    train = np.zeros(7, dtype=TRAIN_DTYPE)
    train["seg_idx"] = [0, 0, 0, 0, 1, 1, 1]
    train["start_sample"] = [0, 256, 512, 2048, 0, 256, 1024]
    stream = np.zeros(5, dtype=EVAL_DTYPE)
    stream["seg_idx"] = [0, 0, 0, 1, 1]
    stream["start_sample"] = [0, 512, 1024, 0, 512]
    x_train, x_stream = case_features(train, stream, timeline, raw_dir, WINDOW)
    for table, out in ((train, x_train), (stream, x_stream)):
        for row, (seg, start) in enumerate(
            zip(table["seg_idx"], table["start_sample"], strict=True)
        ):
            window = raw[seg][None, :, start : start + WINDOW]
            assert np.array_equal(out[row], band_power(window, FS)[0])


def test_case_features_refuse_a_wrong_cache(tmp_path: Path) -> None:
    segments = (Segment("chb90_01.edf", 0.0, WINDOW * 2, True, "2000-01-01T00:00:00"),)
    timeline = Timeline("chb90", FS, ("A", "B"), "2000-01-01T00:00:00", 0.25, segments, (), ())
    np.save(timeline.cache_path(tmp_path, 0), np.zeros((3, WINDOW * 2), dtype=np.int16))
    stream = np.zeros(1, dtype=EVAL_DTYPE)
    with pytest.raises(ValueError, match="expected int16"):
        case_features(np.zeros(0, dtype=TRAIN_DTYPE), stream, timeline, tmp_path, WINDOW)
    np.save(timeline.cache_path(tmp_path, 0), np.zeros((2, WINDOW), dtype=np.int16))
    stream["start_sample"] = 256
    with pytest.raises(ValueError, match="past the cache"):
        case_features(np.zeros(0, dtype=TRAIN_DTYPE), stream, timeline, tmp_path, WINDOW)
