"""Tests for seizure.golden.filter_coeffs (Task 3.1): the NumPy designs against SciPy,
and the N3 quantisation against exact rational arithmetic."""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from seizure.config import load_config
from seizure.golden.filter_coeffs import (
    COEFF_FILE_VERSION,
    butter_bandpass_sos,
    coeffs_path,
    design_sos,
    load_coeffs,
    notch_sos,
    pole_radii,
    quantize_sos,
    save_coeffs,
)

#: The N3 coefficients of the default config (60 Hz notch). They are the contract the
#: hardware implements: a change needs a logged decision and new vectors (R8).
N3_60HZ = [
    [16375227, -3210106, 16375227, -3210106, 15973237],
    [2301161, 4602323, 2301161, -11984400, 4495857],
    [16777216, -33554432, 16777216, -33263368, 16488715],
]


@pytest.fixture(scope="module")
def cfg(default_config_path: Path):
    return load_config(default_config_path)


def scipy_sos(notch_hz: float, cfg) -> np.ndarray:
    b, a = signal.iirnotch(notch_hz, cfg.filter.notch_q, fs=cfg.data.fs)
    band = signal.butter(
        cfg.filter.bandpass_order,
        list(cfg.filter.bandpass_hz),
        "bandpass",
        fs=cfg.data.fs,
        output="sos",
    )
    return np.vstack([np.concatenate([b, a]), band])


# ------------------------------------------------------------------------------ design


@pytest.mark.parametrize("notch_hz", [60.0, 50.0])
def test_design_matches_scipy_exactly(cfg, notch_hz: float) -> None:
    ours = design_sos(cfg, notch_hz=notch_hz)
    assert ours.shape == (3, 6)
    assert ours.dtype == np.float64
    np.testing.assert_array_equal(ours, scipy_sos(notch_hz, cfg))


def test_design_uses_the_config_notch(cfg) -> None:
    np.testing.assert_array_equal(design_sos(cfg), design_sos(cfg, notch_hz=60.0))
    cfg50 = cfg.model_copy(update={"filter": cfg.filter.model_copy(update={"notch_hz": 50.0})})
    np.testing.assert_array_equal(design_sos(cfg50), scipy_sos(50.0, cfg))


@pytest.mark.parametrize("order", [2, 4, 6])
@pytest.mark.parametrize(
    "band", [(0.5, 40.0), (0.1, 30.0), (1.0, 70.0), (0.3, 45.0), (2.0, 100.0), (0.5, 127.0)]
)
def test_bandpass_matches_scipy_exactly(order: int, band: tuple[float, float]) -> None:
    ours = butter_bandpass_sos(order, band, 256.0)
    theirs = signal.butter(order, list(band), "bandpass", fs=256.0, output="sos")
    np.testing.assert_array_equal(ours, theirs)


@pytest.mark.parametrize("f0", [10.0, 50.0, 60.0, 100.0])
@pytest.mark.parametrize("q", [5.0, 30.0, 50.0])
def test_notch_matches_scipy_exactly(f0: float, q: float) -> None:
    b, a = signal.iirnotch(f0, q, fs=256.0)
    np.testing.assert_array_equal(notch_sos(f0, q, 256.0), np.concatenate([b, a]))


def test_sections_are_in_the_n3_order(cfg) -> None:
    sos = design_sos(cfg)
    # 1: the notch, with its zeros on the unit circle at 60 Hz.
    zeros = np.roots(sos[0, :3])
    np.testing.assert_allclose(np.abs(zeros), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.abs(np.angle(zeros)), 2 * np.pi * 60 / 256, atol=1e-12)
    # 2 and 3: SciPy puts the poles nearest the unit circle last, with the zeros at z = 1,
    # and the gain in the first band-pass section.
    radii = pole_radii(quantize_sos(sos))
    assert radii[2] > radii[1]
    np.testing.assert_array_equal(sos[2, :3], [1.0, -2.0, 1.0])
    np.testing.assert_allclose(sos[1, :3] / sos[1, 0], [1.0, 2.0, 1.0])


def test_design_refuses_other_bandpass_orders(cfg) -> None:
    other = cfg.model_copy(update={"filter": cfg.filter.model_copy(update={"bandpass_order": 4})})
    with pytest.raises(ValueError, match="three biquads"):
        design_sos(other)


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: notch_sos(128.0, 30.0, 256.0), "notch frequency"),
        (lambda: notch_sos(0.0, 30.0, 256.0), "notch frequency"),
        (lambda: notch_sos(60.0, 0.0, 256.0), "quality factor"),
        (lambda: butter_bandpass_sos(3, (0.5, 40.0), 256.0), "even"),
        (lambda: butter_bandpass_sos(2, (40.0, 0.5), 256.0), "0 < low < high"),
        (lambda: butter_bandpass_sos(2, (0.5, 128.0), 256.0), "0 < low < high"),
    ],
)
def test_design_rejects_bad_parameters(call, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        call()


# -------------------------------------------------------------------------- quantisation


def ref_quantize(c: float, frac: int) -> int:
    """floor(c × 2^frac + 1/2) in exact rational arithmetic."""
    return math.floor(Fraction(c) * 2**frac + Fraction(1, 2))


def test_default_coefficients_are_pinned(cfg) -> None:
    q = quantize_sos(design_sos(cfg), cfg.filter.coef_frac_bits)
    assert q.dtype == np.int32
    assert q.flags["C_CONTIGUOUS"], "SciPy's sosfilt needs C order"
    assert q.tolist() == N3_60HZ


def test_section3_b1_sits_at_the_26_bit_minimum(cfg) -> None:
    """O4 and D37: b1 = -2.0 quantises to exactly -2^25, which still fits."""
    q = quantize_sos(design_sos(cfg))
    assert int(q[2, 1]) == -(2**25)


def test_quantize_matches_exact_rounding(rng: np.random.Generator) -> None:
    sos = np.ones((200, 6))
    sos[:, [0, 1, 2, 4, 5]] = rng.uniform(-1.999, 1.999, size=(200, 5))
    # Exact ties at half an LSB, both signs: floor(x + 0.5) rounds them up.
    sos[0, [0, 1, 2, 4, 5]] = [0.5 / 2**24, -0.5 / 2**24, 1.5 / 2**24, -1.5 / 2**24, -2.5 / 2**24]
    q = quantize_sos(sos, 24)
    expected = [[ref_quantize(float(c), 24) for c in row[[0, 1, 2, 4, 5]]] for row in sos]
    assert q.tolist() == expected
    assert q[0].tolist() == [1, 0, 2, -1, -2]


@pytest.mark.parametrize(
    ("value", "fits"),
    [
        (-2.0, True),  # -2^25
        (2.0 - 2.0**-24, True),  # 2^25 - 1
        (2.0, False),  # 2^25
        (2.0 - 2.0**-25, False),  # rounds up to 2^25
        (-2.0 - 2.0**-24, False),  # -2^25 - 1
    ],
)
def test_quantize_checks_the_26_bit_range(value: float, fits: bool) -> None:
    sos = np.array([[0.5, value, 0.25, 1.0, 0.0, 0.0]])
    if fits:
        assert int(quantize_sos(sos)[0, 1]) == ref_quantize(value, 24)
    else:
        with pytest.raises(ValueError, match="26-bit"):
            quantize_sos(sos)


@pytest.mark.parametrize(
    ("sos", "match"),
    [
        (np.ones((3, 5)), "shape"),
        (np.array([[1.0, 0.0, 0.0, 2.0, 0.0, 0.0]]), "a0 == 1"),
        (np.array([[np.nan, 0.0, 0.0, 1.0, 0.0, 0.0]]), "finite"),
    ],
)
def test_quantize_rejects_bad_arrays(sos: np.ndarray, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        quantize_sos(sos)


def test_pole_radii_of_the_default_filter(cfg) -> None:
    radii = pole_radii(quantize_sos(design_sos(cfg)))
    assert np.all(radii < 1.0), "every section must be stable"
    np.testing.assert_allclose(radii, [0.975745, 0.517662, 0.991365], atol=1e-6)


# ---------------------------------------------------------------------------- JSON files


def test_coeffs_path_names() -> None:
    assert coeffs_path(Path("x"), 60.0) == Path("x/filter_coeffs_60hz.json")
    assert coeffs_path(Path("x"), 50) == Path("x/filter_coeffs_50hz.json")


def test_save_and_load_round_trip(cfg, tmp_path: Path) -> None:
    sos = design_sos(cfg)
    q = quantize_sos(sos)
    path = tmp_path / "sub" / "filter_coeffs_60hz.json"
    save_coeffs(path, q, sos, frac_bits=24, meta={"notch_hz": 60.0})
    loaded = load_coeffs(path)
    assert loaded.dtype == np.int32
    np.testing.assert_array_equal(loaded, q)
    data = json.loads(path.read_text())
    assert data["version"] == COEFF_FILE_VERSION
    assert data["notch_hz"] == 60.0
    assert data["layout"] == ["b0", "b1", "b2", "a1", "a2"]
    np.testing.assert_array_equal(data["sos_float"], sos)
    assert list(path.parent.iterdir()) == [path], "no temporary files left behind"


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"version": 99}, "version"),
        ({"coeffs": [[1, 2, 3, 4, 5]]}, "sections"),
        ({"coeffs": [[2**25, 0, 0, 0, 0]] * 3}, "26-bit"),
    ],
)
def test_load_rejects_bad_files(cfg, tmp_path: Path, change: dict, match: str) -> None:
    path = tmp_path / "c.json"
    save_coeffs(path, quantize_sos(design_sos(cfg)), design_sos(cfg), frac_bits=24)
    data = {**json.loads(path.read_text()), **change}
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=match):
        load_coeffs(path)
