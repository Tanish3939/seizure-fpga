"""Tests for seizure.data.filter_report: Task 3.3's SNR check, the responses, the state
bound (D37) and the figure."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from seizure.config import load_config
from seizure.data.filter_report import (
    MEASURED_HZ,
    SNR_MIN_DB,
    SNR_SECONDS,
    SNR_SKIP_S,
    TABLE_HZ,
    freq_response,
    measured_gain,
    quantised_sos,
    response_table,
    snr_db,
    state_bound,
    synthetic_eeg,
    write_response_figure,
)
from seizure.golden.filter_coeffs import design_sos, quantize_sos
from seizure.golden.filter_fixed import N3_FORMAT


@pytest.fixture(scope="module")
def cfg(default_config_path: Path):
    return load_config(default_config_path)


@pytest.fixture(scope="module")
def sos(cfg) -> np.ndarray:
    return design_sos(cfg)


@pytest.fixture(scope="module")
def coeffs(sos) -> np.ndarray:
    return quantize_sos(sos)


def test_snr_is_at_least_80_db(cfg, sos, coeffs) -> None:
    """Task 3.3: 10 minutes of synthetic EEG, SNR >= 80 dB after the first 30 s."""
    x16 = synthetic_eeg(SNR_SECONDS, cfg.data.fs, np.random.default_rng(cfg.seed))
    assert x16.size == 600 * 256
    snr = snr_db(x16, coeffs, sos, cfg.data.fs, skip_s=SNR_SKIP_S)
    assert snr >= SNR_MIN_DB, f"SNR {snr:.1f} dB is below {SNR_MIN_DB} dB"
    assert snr < 120, "an implausibly high SNR suggests the comparison is broken"


def test_snr_drops_when_the_filter_is_wrong(cfg, sos, coeffs) -> None:
    x16 = synthetic_eeg(120.0, cfg.data.fs, np.random.default_rng(cfg.seed))
    wrong = coeffs.copy()
    wrong[1, 0] += 2000  # a gain error of about 1e-4 in one section
    good = snr_db(x16, coeffs, sos, cfg.data.fs)
    bad = snr_db(x16, wrong, sos, cfg.data.fs)
    assert bad < good - 10


def test_synthetic_eeg_holds_the_four_parts(cfg) -> None:
    fs = cfg.data.fs
    x = synthetic_eeg(SNR_SECONDS, fs, np.random.default_rng(cfg.seed))
    assert x.dtype == np.int16
    f, p = signal.welch(x.astype(float), fs=fs, nperseg=8192)

    def band(lo: float, hi: float) -> float:
        return float(p[(f >= lo) & (f < hi)].mean())

    assert band(59.5, 60.5) > 100 * band(55, 58), "strong 60 Hz hum"
    assert band(9.8, 10.2) > 3 * band(8, 9.5), "a 10 Hz rhythm"
    assert band(2, 4) > band(20, 30), "1/f noise falls with frequency"
    assert band(0.0, 0.05) > band(1, 2), "slow drift"
    again = synthetic_eeg(SNR_SECONDS, fs, np.random.default_rng(cfg.seed))
    np.testing.assert_array_equal(x, again)
    with pytest.raises(ValueError):
        synthetic_eeg(0.001, fs, np.random.default_rng(0))


def test_snr_refuses_a_signal_shorter_than_the_skip(sos, coeffs) -> None:
    with pytest.raises(ValueError, match="settling"):
        snr_db(np.zeros(100, dtype=np.int16), coeffs, sos, 256.0)


def test_quantised_sos_is_exact(coeffs) -> None:
    q = quantised_sos(coeffs)
    assert q.shape == (3, 6)
    np.testing.assert_array_equal(q[:, 3], 1.0)
    np.testing.assert_array_equal(q[:, [0, 1, 2, 4, 5]] * 2**24, coeffs)


def test_fixed_response_follows_the_float_design(sos, coeffs) -> None:
    freqs = np.geomspace(0.5, 40.0, 400)
    hf = np.abs(freq_response(sos, freqs, 256.0))
    hq = np.abs(freq_response(quantised_sos(coeffs), freqs, 256.0))
    diff_db = np.abs(20 * np.log10(hq / hf))
    assert diff_db.max() < 0.01
    # The notch and the band edges.
    at = np.abs(freq_response(sos, np.array([60.0, 0.5, 40.0, 10.0]), 256.0))
    assert at[0] < 1e-6
    np.testing.assert_allclose(20 * np.log10(at[1:3]), -3.01, atol=0.1)
    np.testing.assert_allclose(at[3], 1.0, atol=0.01)


@pytest.mark.parametrize("freq", [1.0, 10.0, 35.0, 60.0, 100.0])
def test_measured_gain_matches_the_quantised_response(coeffs, freq: float) -> None:
    expected = float(np.abs(freq_response(quantised_sos(coeffs), np.array([freq]), 256.0))[0])
    assert measured_gain(coeffs, freq, 256.0) == pytest.approx(expected, abs=2e-4)


def test_response_table(cfg, sos, coeffs) -> None:
    coeff_set = {"coeffs": coeffs.tolist(), "sos_float": sos.tolist()}
    r = response_table(coeff_set, cfg, N3_FORMAT)
    assert r["passband_hz"] == [0.5, 40.0]
    assert abs(r["max_passband_diff_db"]) < 0.01
    assert 0.5 <= r["max_passband_diff_hz"] <= 40.0
    assert [row["hz"] for row in r["table"]] == [float(f) for f in TABLE_HZ]
    at = {row["hz"]: row for row in r["table"]}
    assert at[60.0]["fixed_db"] < -60 and at[60.0]["float_db"] < -60
    assert at[10.0]["fixed_db"] == pytest.approx(at[10.0]["float_db"], abs=0.01)
    assert [m["hz"] for m in r["measured"]] == list(MEASURED_HZ)
    for m in r["measured"]:
        assert m["measured_gain"] == pytest.approx(m["fixed_gain"], abs=2e-4)


def test_state_bound_is_the_d37_analysis(coeffs) -> None:
    b = state_bound(coeffs)
    assert b["worst_state"] == "y3"
    assert b["worst_log2"] == pytest.approx(32.32, abs=0.01)
    assert b["limit_log2"] == 37
    assert b["saturation_log2"] == 39
    # The cascade's output impulse response, from SciPy, has the same l1 norm as y3's.
    impulse = np.zeros(40_000)
    impulse[0] = 1.0
    h = signal.sosfilt(quantised_sos(coeffs), impulse)
    assert b["l1_norms"]["y3"] == pytest.approx(np.abs(h).sum(), rel=1e-9)
    assert set(b["l1_norms"]) == {f"{n}{k}" for k in (1, 2, 3) for n in ("y", "s1_", "s2_")}


def test_response_figure_is_a_png(sos, coeffs, tmp_path: Path) -> None:
    path = tmp_path / "figures" / "response.png"
    write_response_figure(path, sos, coeffs, 256.0, (0.5, 40.0))
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert [p.name for p in path.parent.iterdir()] == ["response.png"]
