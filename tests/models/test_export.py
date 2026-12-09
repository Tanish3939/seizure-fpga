"""Tests for seizure.models.export: integer weights, biases and shifts (Task 5.4)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from seizure.golden.blob import pack, unpack
from seizure.models.export import Export, ExportError, export_profile, int_shift
from seizure.models.fold_bn import fold
from seizure.models.qcnn import QuantSeizureNet, calibrate, layer_scales

COEFFS = np.arange(15, dtype=np.int64).reshape(3, 5) - 7


def test_int_shift() -> None:
    assert int_shift(2.0**-4, 2.0**-8, 1.0, "conv1") == 4
    assert int_shift(2.0**-4, 2.0**-8, 2.0**-4, "conv2") == 8
    assert int_shift(1.0, 1.0, 1.0, "conv3") == 0
    with pytest.raises(ExportError, match="power of two"):
        int_shift(0.75, 2.0**-8, 1.0, "conv1")
    with pytest.raises(ExportError, match=r"outside \[0, 31\]"):
        int_shift(2.0**-10, 2.0**-8, 1.0, "conv1")  # would be a left shift
    with pytest.raises(ExportError, match=r"outside \[0, 31\]"):
        int_shift(1.0, 2.0**-30, 2.0**-2, "conv1")


def test_export_matches_the_quantisers(make_fp32, x8_batches) -> None:
    q = QuantSeizureNet(fold(make_fp32("v1", 8, seed=1)))
    calibrate(q, x8_batches(8))
    exp = export_profile(
        q, profile_id=6002, input_shift=5, filter_coeffs=COEFFS, default_alert_thresh=-3, window=512
    )
    p = exp.profile
    scales = layer_scales(q, 512)
    assert (p.profile_id, p.n_channels, p.arch_id, p.input_shift) == (6002, 8, 1, 5)
    assert p.default_alert_thresh == -3 and np.array_equal(p.filter_coeffs, COEFFS)
    for i, conv in enumerate(q.convs, start=1):
        assert np.array_equal(p.weights[i - 1], conv.quant_weight().int().numpy())
        s = scales[f"w{i}"] * scales[f"in{i}"]
        assert np.array_equal(p.biases[i - 1], np.round(conv.bias.detach().numpy() / s))
        assert p.shifts[i - 1] == round(np.log2(scales[f"out{i}"] / s))
    assert np.array_equal(p.weights[3], q.fc.quant_weight().int().numpy())
    assert exp.score_scale == scales["w_fc"] * scales["out3"]
    assert unpack(pack(p)) == p
    assert q.training  # export restores the mode it found


def test_weights_at_limit(make_fp32, x8_batches) -> None:
    q = QuantSeizureNet(fold(make_fp32("v1", 4, seed=2)))
    calibrate(q, x8_batches(4))
    with torch.no_grad():  # one conv2 weight at exactly a power of two maps to 127.x -> 127
        w = q.convs[1].weight
        w.mul_(0.5 / w.abs().max())
        w[0, 0, 0] = 0.5
    exp = export_profile(
        q, profile_id=1, input_shift=0, filter_coeffs=COEFFS, default_alert_thresh=0, window=512
    )
    shares = exp.weights_at_limit()
    assert len(shares) == 4
    assert shares[1] == pytest.approx(np.mean(np.abs(exp.profile.weights[1]) == 127))
    assert shares[1] > 0
    assert isinstance(exp, Export)
