"""AdaBN and power-of-two post-training quantisation (SPEC.md, Task 6.1)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from seizure.config import load_config
from seizure.golden.blob import pack, unpack
from seizure.golden.cnn_int import infer_batch
from seizure.models.fold_bn import fold as fold_bn
from seizure.models.qcnn import QuantSeizureNet, calibrate_max_abs, layer_scales
from seizure.personalize.adabn import CALIB_CHUNK, adabn, batches_of, ptq_export, ptq_model
from seizure.train.train_qat import profile_coeffs


def _windows(seed: int, n: int = 64, n_ch: int = 4, *, mean: float = 0.0, std: float = 40.0):
    """Integer windows as float32 x8, ``[n, n_ch, 512]``."""
    rng = np.random.default_rng(seed)
    x = np.clip(np.rint(rng.normal(mean, std, (n, n_ch, 512))), -128, 127)
    return torch.from_numpy(x.astype(np.float32))


def _norms(model):
    return [block.bn for block in model.blocks]


def test_adabn_sets_each_running_statistic_to_the_windows(make_fp32) -> None:
    model = make_fp32("v1", 4)
    x = _windows(1)
    adapted = adabn(model, x)
    with torch.no_grad():
        c1 = adapted.conv1.conv(x)
    torch.testing.assert_close(adapted.conv1.bn.running_mean, c1.mean(dim=(0, 2)))
    torch.testing.assert_close(
        adapted.conv1.bn.running_var, c1.var(dim=(0, 2), unbiased=True), rtol=1e-4, atol=1e-5
    )
    # Deeper layers see the layers before them normalised by the new statistics: in eval
    # mode their outputs are normalised again (mean 0, variance 1 up to n / (n - 1)).
    with torch.no_grad():
        h = adapted.conv1(x)
        c2 = adapted.conv2.conv(h)
        z2 = adapted.conv2.bn(c2)
    bn2 = adapted.conv2.bn
    normalised = (z2 - bn2.bias[None, :, None]) / bn2.weight[None, :, None]
    torch.testing.assert_close(
        normalised.mean(dim=(0, 2)), torch.zeros(c2.shape[1]), atol=0.05, rtol=0
    )
    assert not adapted.training


def test_adabn_changes_only_the_statistics_of_a_copy(make_fp32) -> None:
    model = make_fp32("v1", 4)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    momenta = [bn.momentum for bn in _norms(model)]
    adapted = adabn(model, _windows(2))
    for k, v in model.state_dict().items():  # the input model is untouched
        assert torch.equal(v, before[k]), k
    params = dict(model.named_parameters())
    for name, p in adapted.named_parameters():  # weights and affine stay the same
        assert torch.equal(p, params[name]), name
    for old, new in zip(_norms(model), _norms(adapted), strict=True):
        assert not torch.allclose(old.running_mean, new.running_mean)
        assert not torch.allclose(old.running_var, new.running_var)
    assert [bn.momentum for bn in _norms(adapted)] == momenta


def test_the_statistics_follow_the_data(make_fp32) -> None:
    """A louder recording gives larger variances; a shifted one, other means."""
    model = make_fp32("v1", 4)
    quiet = adabn(model, _windows(3, std=10.0))
    loud = adabn(model, _windows(3, std=40.0))
    shifted = adabn(model, _windows(3, mean=30.0, std=10.0))
    ratio = loud.conv1.bn.running_var / quiet.conv1.bn.running_var
    assert torch.all(ratio > 10.0)  # conv1 is linear: about 16 times, its bias aside
    assert not torch.allclose(shifted.conv1.bn.running_mean, quiet.conv1.bn.running_mean)


def test_adabn_needs_a_batch(make_fp32) -> None:
    model = make_fp32("v1", 4)
    with pytest.raises(ValueError, match="at least 2 windows"):
        adabn(model, _windows(4, n=1))
    with pytest.raises(ValueError, match="at least 2 windows"):
        adabn(model, _windows(4)[0])


def test_ptq_gives_power_of_two_scales_that_cover_the_largest_activations(make_fp32) -> None:
    model = adabn(make_fp32("v1", 4), _windows(5))
    batches = [_windows(s) for s in (6, 7)]
    quant = ptq_model(model, batches)
    reference = QuantSeizureNet(fold_bn(model))
    maxima = calibrate_max_abs(reference, batches)
    scales = layer_scales(quant, 512)
    for i, m in enumerate(maxima, start=1):
        s = scales[f"out{i}"]
        assert s == 2.0 ** math.ceil(math.log2(m / 256.0)), i  # the smallest that reaches m
        assert 256 * s >= m > 128 * s
    assert scales == layer_scales(reference.eval(), 512)
    assert not quant.training


def test_a_ptq_profile_scores_exactly_as_the_quantised_model(
    make_fp32, default_config_path
) -> None:
    cfg = load_config(default_config_path)
    model = adabn(make_fp32("v1", 4, seed=3), _windows(8))
    calib = [_windows(9), _windows(10)]
    export = ptq_export(
        model,
        calib,
        profile_id=1101,
        input_shift=3,
        filter_coeffs=profile_coeffs(cfg),
        window=cfg.data.window_samples,
    )
    profile = export.profile
    assert unpack(pack(profile)) == profile  # packs, unpacks and validates (H4)
    assert profile.profile_id == 1101 and profile.input_shift == 3
    quant = ptq_model(model, calib)
    x = _windows(11, n=48)
    with torch.no_grad():
        z = quant(x).double()
    brevitas_scores = ((z[:, 1] - z[:, 0]) / export.score_scale).numpy()
    golden = infer_batch(profile, x.numpy().astype(np.int64))["score"]
    np.testing.assert_array_equal(brevitas_scores, golden)


def test_calibration_batches() -> None:
    x = _windows(12, n=CALIB_CHUNK + 5)
    parts = batches_of(x)
    assert [p.shape[0] for p in parts] == [CALIB_CHUNK, 5]
    listed = [x[:3], x[3:6]]
    assert batches_of(listed) is listed  # a sequence is read as it is, possibly lazily
    assert len(batches_of(b for b in listed)) == 2
    with pytest.raises(ValueError, match="no calibration windows"):
        batches_of([])
    with pytest.raises(ValueError, match="expected windows"):
        batches_of(x[:0])
