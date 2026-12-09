"""Tests for seizure.models.qcnn: the Brevitas QAT network (Task 5.2)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from brevitas.nn import QuantReLU
from brevitas.quant_tensor import IntQuantTensor

from seizure.golden.cnn_int import infer_batch
from seizure.models.export import ExportError, export_profile
from seizure.models.fold_bn import fold
from seizure.models.qcnn import (
    HalfUpMean,
    QuantSeizureNet,
    RoundHalfUpSte,
    Uint8ActPoT,
    calibrate,
    exact_convs,
    layer_scales,
)

COEFFS = np.zeros((3, 5), dtype=np.int64)


def _calibrated(make_fp32, x8_batches, variant="v1", n_ch=4, bits=(8, 8), seed=0):
    q = QuantSeizureNet(fold(make_fp32(variant, n_ch, seed=seed)), *bits)
    batches = x8_batches(n_ch, seed=seed)
    assert calibrate(q, batches) == len(batches)
    return q, batches


def _one_qat_step(q: QuantSeizureNet, x: torch.Tensor) -> None:
    optimizer = torch.optim.AdamW(q.parameters(), lr=1e-3)
    q.train()
    y = torch.arange(x.shape[0]) % 2
    loss = F.cross_entropy(q(x), y)
    loss.backward()
    optimizer.step()


def _is_power_of_two(scale: torch.Tensor) -> bool:
    values = scale.detach().reshape(-1)
    v = float(values[0])
    return bool(torch.all(values == v)) and v > 0 and math.log2(v).is_integer()


def _all_scales(q: QuantSeizureNet, x: torch.Tensor) -> dict[str, torch.Tensor]:
    """Every scale the model reports in one forward pass."""
    scales: dict[str, torch.Tensor] = {}
    t = q.quant_input(x)
    scales["input"] = t.scale
    for i, (conv, relu) in enumerate(zip(q.convs, q.relus, strict=True), start=1):
        scales[f"w{i}"] = conv.quant_weight().scale
        acc = conv(t)
        scales[f"acc{i}"] = acc.scale  # S_w · S_in, which is also the bias scale
        t = relu(acc)
        scales[f"act{i}"] = t.scale
        if q.pools[i - 1] > 1:
            t = F.max_pool1d(t, q.pools[i - 1])
            scales[f"pool{i}"] = t.scale
    g = q.gap(t)
    scales["g"] = g.scale
    scales["w_fc"] = q.fc.quant_weight().scale
    return scales


def test_every_scale_is_an_exact_power_of_two(make_fp32, x8_batches) -> None:
    # SPEC.md, Task 5.2: every scale the model reports is an exact power of two.
    q, batches = _calibrated(make_fp32, x8_batches)
    for mode in ("calibrated", "after a QAT step"):
        if mode == "after a QAT step":
            _one_qat_step(q, batches[0])
        for training in (True, False):
            q.train(training)
            with torch.no_grad():
                scales = _all_scales(q, batches[1])
            bad = {
                k: v.reshape(-1)[:1].tolist() for k, v in scales.items() if not _is_power_of_two(v)
            }
            assert not bad, (mode, training, bad)
        values = layer_scales(q, 512)
        assert all(math.log2(v).is_integer() for v in values.values()), values


@pytest.mark.parametrize(("variant", "n_ch"), [("v0", 4), ("v1", 8), ("v2", 2)])
def test_the_exported_profile_reproduces_the_model_bit_for_bit(
    make_fp32, x8_batches, variant: str, n_ch: int
) -> None:
    q, batches = _calibrated(make_fp32, x8_batches, variant, n_ch, seed=n_ch)
    _one_qat_step(q, batches[0])
    exp = export_profile(
        q, profile_id=7, input_shift=4, filter_coeffs=COEFFS, default_alert_thresh=0, window=512
    )
    q.eval()
    x = batches[2]
    with torch.no_grad():
        trace = q.trace(x)
    golden = infer_batch(exp.profile, x.numpy().astype(np.int64))
    for key in ("conv1", "conv2", "conv3", "g"):
        brevitas = (trace[key].value / trace[key].scale).numpy()
        assert np.array_equal(brevitas, golden[key]), key
    z = (trace["z"].double() / exp.score_scale).numpy()
    assert np.array_equal(z, golden["z"])
    assert np.array_equal(z[:, 1] - z[:, 0], golden["score"])


def test_round_half_up_ste() -> None:
    x = torch.tensor([-1.5, -0.5, 0.5, 1.5, 2.5, 2.49], requires_grad=True)
    y = RoundHalfUpSte()(x)
    assert y.tolist() == [-1.0, 0.0, 1.0, 2.0, 3.0, 2.0]
    y.sum().backward()
    assert x.grad.tolist() == [1.0] * 6  # straight through


def test_activations_round_half_up_like_n1() -> None:
    relu = QuantReLU(act_quant=Uint8ActPoT, return_quant_tensor=True)
    relu.train()
    with torch.no_grad():
        relu(torch.linspace(0.0, 200.0, 1000))
    for module in relu.modules():
        if hasattr(module, "init_scale"):
            module.init_scale()
    relu.eval()
    out = relu(torch.tensor([0.5, 1.5, 2.5, 3.5, -2.0, 300.0]))
    assert float(out.scale.detach()) == 1.0  # 2^ceil(log2 200) / 256
    assert out.value.tolist() == [1.0, 2.0, 3.0, 4.0, 0.0, 255.0]  # half-even would give 0, 2


def test_the_average_rounds_half_up_and_keeps_the_scale() -> None:
    scale = torch.tensor(0.25)
    ints = torch.tensor([[[1.0, 2.0], [1.0, 1.0], [0.0, 1.0]]])  # means 1.5, 1, 0.5
    t = IntQuantTensor(ints * scale, scale, torch.tensor(0.0), torch.tensor(8.0), False, False)
    g = HalfUpMean()(t)
    assert float(g.scale) == 0.25
    assert (g.value / g.scale).tolist() == [[2.0, 1.0, 1.0]]


def test_the_int4_model(make_fp32, x8_batches) -> None:
    q, batches = _calibrated(make_fp32, x8_batches, bits=(4, 4))
    q.eval()
    with torch.no_grad():
        trace = q.trace(batches[0])
    for conv in [*q.convs, q.fc]:
        w = conv.quant_weight().int()
        assert int(w.abs().max()) <= 7
    for key in ("conv1", "conv2", "conv3"):
        ints = trace[key].value / trace[key].scale
        assert float(ints.min()) >= 0 and float(ints.max()) <= 15
        assert torch.equal(ints, torch.round(ints))
    with pytest.raises(ExportError, match="8-bit"):
        export_profile(
            q, profile_id=1, input_shift=0, filter_coeffs=COEFFS, default_alert_thresh=0, window=512
        )


def test_calibration_needs_data(make_fp32) -> None:
    q = QuantSeizureNet(fold(make_fp32()))
    with pytest.raises(ValueError, match="at least one batch"):
        calibrate(q, [])


def test_convolutions_add_exactly_and_leave_the_flag_alone(make_fp32, x8_batches) -> None:
    # A stride-1, undilated conv3 (v0) on a batch of 16 or more is the case NNPACK
    # computes by FFT; inside the model the accumulator must still be an exact integer.
    q, batches = _calibrated(make_fp32, x8_batches, "v0", 4, seed=9)
    q.eval()
    before = torch._C._get_nnpack_enabled()
    with torch.no_grad():
        trace = q.trace(batches[1])
        with exact_convs():
            acc = q.convs[2](trace["conv2"])
    assert torch._C._get_nnpack_enabled() == before
    units = acc.value / acc.scale
    assert torch.equal(units, torch.round(units))
