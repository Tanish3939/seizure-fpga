"""Tests for seizure.data.edf_io on synthetic EDF files (SPEC.md, Task 1.3, N2)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from seizure.data.edf_io import (
    EdfError,
    MissingChannels,
    match_channels,
    normalise_label,
    read_channels,
    read_header,
)

CHANNELS = ["FP1-F7", "F7-T7", "FP2-F8", "F8-T8"]
START = datetime(2076, 11, 6, 11, 42, 54)


@pytest.mark.parametrize(
    ("labels", "names", "expected"),
    [
        (["FP1-F7", "F7-T7"], ["FP1-F7", "F7-T7"], [0, 1]),
        ([" fp1-f7 ", "F7-t7"], ["FP1-F7", "f7-t7"], [0, 1]),  # case and spaces ignored
        (["T8-P8", "FP1-F7", "T8-P8"], ["T8-P8"], [0]),  # first match wins
        (["-", "FP1-F7", "-"], ["FP1-F7"], [1]),
        (["F7-T7", "FP1-F7"], ["FP1-F7", "F7-T7"], [1, 0]),  # config order, not file order
    ],
)
def test_match_channels(labels, names, expected) -> None:
    assert match_channels(labels, names) == expected


def test_match_channels_reports_every_missing_name() -> None:
    with pytest.raises(MissingChannels) as excinfo:
        match_channels(["FP1-F7", "-", "F7-CS2"], ["FP1-F7", "F7-T7", "-", "FP2-F8"], "x.edf")
    assert excinfo.value.missing == ("F7-T7", "-", "FP2-F8")
    assert "x.edf" in str(excinfo.value)


def test_normalise_label() -> None:
    assert normalise_label("  Fp1-F7 ") == "FP1-F7"


def test_read_channels_returns_raw_digital_int16(write_edf, tmp_path: Path, rng) -> None:
    labels = ["FP1-F7", "-", "F7-T7", "fp2-f8 ", "F8-T8", "T8-P8", "T8-P8"]
    data = rng.integers(-2048, 2048, size=(len(labels), 256 * 3))
    path = write_edf(tmp_path / "a.edf", labels, data, START)
    samples, uv, start = read_channels(path, CHANNELS, 256.0)
    assert samples.dtype == np.int16
    assert samples.shape == (4, 256 * 3)
    np.testing.assert_array_equal(samples, data[[0, 2, 3, 4]])
    np.testing.assert_allclose(uv, 1600.0 / 4095.0, rtol=1e-12)
    assert start == START


def test_scale_follows_the_header_and_the_unit(write_edf, tmp_path: Path) -> None:
    data = np.zeros((4, 256), dtype=np.int64)
    scales = [
        (-800.0, 800.0, -2048, 2047),
        (-3.2, 3.2, -32768, 32767),  # millivolts
        (-800.0, 800.0, -2048, 2047),
        (-1600.0, 1600.0, -2048, 2047),
    ]
    dims = "mV"
    path = write_edf(tmp_path / "b.edf", CHANNELS, data, START, scales=scales, dimension=dims)
    _, uv, _ = read_channels(path, CHANNELS, 256.0)
    np.testing.assert_allclose(
        uv,
        [1600 / 4095 * 1e3, 6.4 / 65535 * 1e3, 1600 / 4095 * 1e3, 3200 / 4095 * 1e3],
        rtol=1e-9,
    )


def test_missing_channel_raises(write_edf, tmp_path: Path) -> None:
    labels = ["FP1-F7", "F7-T7", "FP2-F8", "-"]
    path = write_edf(tmp_path / "c.edf", labels, np.zeros((4, 256)), START)
    with pytest.raises(MissingChannels) as excinfo:
        read_channels(path, CHANNELS, 256.0)
    assert excinfo.value.missing == ("F8-T8",)
    assert excinfo.value.path.name == "c.edf"


def test_every_channel_must_be_at_the_configured_rate(write_edf, tmp_path: Path) -> None:
    path = write_edf(tmp_path / "d.edf", CHANNELS, np.zeros((4, 512)), START, fs=512)
    with pytest.raises(EdfError, match="512.0.*expected 256"):
        read_channels(path, CHANNELS, 256.0)


def test_read_header_reads_no_samples(write_edf, tmp_path: Path) -> None:
    labels = [*CHANNELS, "ECG"]
    path = write_edf(tmp_path / "e.edf", labels, np.ones((5, 256 * 4)), START)
    header = read_header(path)
    assert header.labels == tuple(labels)
    assert header.fs == (256.0,) * 5
    assert header.n_samples == (1024,) * 5
    assert header.duration_s == 4.0
    assert header.start == START
    np.testing.assert_allclose(header.channel_scales(["F7-T7", "FP1-F7"]), [1600 / 4095] * 2)
    with pytest.raises(MissingChannels):
        header.channel_scales(["T7-P7"])


def test_unknown_unit_is_rejected(write_edf, tmp_path: Path) -> None:
    path = write_edf(tmp_path / "f.edf", CHANNELS, np.zeros((4, 256)), START, dimension="kPa")
    header = read_header(path)
    assert np.all(np.isnan(header.uv_per_count))
    with pytest.raises(EdfError, match="unknown unit"):
        header.channel_scales(CHANNELS)
    with pytest.raises(EdfError, match="physical dimension"):
        read_channels(path, CHANNELS, 256.0)


def test_unreadable_file_raises_edf_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.edf"
    path.write_bytes(b"not an edf file")
    with pytest.raises(EdfError, match="cannot open"):
        read_header(path)
