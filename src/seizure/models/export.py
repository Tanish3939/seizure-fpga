"""QAT model → integer weights, biases and shifts → profile (SPEC.md, Task 5.4).

For each convolution ``l`` with input scale ``S_in``, weight scale ``S_w`` and activation
scale ``S_out`` (all powers of two):

- weights ``round(w / S_w)``, the integers the Brevitas quantiser forms, checked to lie
  in [-127, 127];
- biases ``round(b / (S_w · S_in))`` as int32, rounded as ``Int32Bias`` rounds;
- the layer shift ``s_l = log2(S_out / (S_w · S_in))``, checked to be an integer in
  [0, 31] (N5).

The FC input scale is the conv3 activation scale, since the rounded average keeps the
scale (N6). The FC output needs no shift: ``z`` stays int32. An integer score times
``S_w,fc · S_g`` is the QAT model's score, so :attr:`Export.score_scale` converts
between the two.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from seizure.golden.arch import ARCH_IDS
from seizure.golden.blob import WEIGHT_MAX, Profile, validate
from seizure.models.qcnn import QuantSeizureNet, layer_scales

__all__ = ["Export", "ExportError", "export_profile", "int_shift"]

_INT32 = (-(1 << 31), (1 << 31) - 1)
_MAX_SHIFT = 31


class ExportError(ValueError):
    """A trained model cannot be written as a profile (a shift or value out of range)."""


def int_shift(s_out: float, s_w: float, s_in: float, layer: str) -> int:
    """``log2(S_out / (S_w · S_in))``, which must be an integer in [0, 31] (N5)."""
    ratio = s_out / (s_w * s_in)
    shift = math.log2(ratio)
    if not shift.is_integer():
        raise ExportError(f"{layer}: S_out / (S_w · S_in) = {ratio} is not a power of two")
    if not 0 <= shift <= _MAX_SHIFT:
        raise ExportError(f"{layer}: shift {int(shift)} is outside [0, {_MAX_SHIFT}] (N5)")
    return int(shift)


@dataclass(frozen=True)
class Export:
    """A profile and what was learned exporting it."""

    profile: Profile
    scales: dict[str, float]
    score_scale: float  # QAT score = integer score × score_scale

    def weights_at_limit(self) -> list[float]:
        """Share of each layer's weights at ±127 (conv1-conv3, then FC)."""
        return [float(np.mean(np.abs(w) == WEIGHT_MAX)) for w in self.profile.weights]


def _int_values(t: torch.Tensor, name: str, lo: int, hi: int) -> np.ndarray:
    v = t.detach().double().cpu().numpy()
    r = np.rint(v)
    if not np.array_equal(r, v):
        raise ExportError(f"{name}: values are not integers")
    if r.size and (r.min() < lo or r.max() > hi):
        raise ExportError(f"{name}: values outside [{lo}, {hi}]")
    return r.astype(np.int64)


def _bias(b: torch.Tensor, scale: float, name: str) -> np.ndarray:
    # As Int32Bias: the float bias over its power-of-two scale, rounded half to even.
    q = torch.round(b.detach().float() / scale)
    return _int_values(q, name, *_INT32)


@torch.no_grad()
def export_profile(
    model: QuantSeizureNet,
    *,
    profile_id: int,
    input_shift: int,
    filter_coeffs: Any,
    default_alert_thresh: int,
    window: int,
) -> Export:
    """The H4 profile of a trained 8-bit QAT model (eval mode)."""
    if model.weight_bits != 8 or model.act_bits != 8:
        raise ExportError("only 8-bit models have profiles; INT4 runs in software only")
    was_training = model.training
    model.eval()
    try:
        scales = layer_scales(model, window)
        weights, biases, shifts = [], [], []
        for i, conv in enumerate(model.convs, start=1):
            s_in, s_w, s_out = scales[f"in{i}"], scales[f"w{i}"], scales[f"out{i}"]
            weights.append(
                _int_values(conv.quant_weight().int(), f"conv{i} weights", -WEIGHT_MAX, WEIGHT_MAX)
            )
            biases.append(_bias(conv.bias, s_w * s_in, f"conv{i} biases"))
            shifts.append(int_shift(s_out, s_w, s_in, f"conv{i}"))
        if scales["g"] != scales["out3"]:
            raise ExportError(f"FC input scale {scales['g']} differs from conv3's {scales['out3']}")
        s_fc = scales["w_fc"] * scales["g"]
        weights.append(
            _int_values(model.fc.quant_weight().int(), "fc weights", -WEIGHT_MAX, WEIGHT_MAX)
        )
        biases.append(_bias(model.fc.bias, s_fc, "fc biases"))
    finally:
        model.train(was_training)
    profile = Profile(
        profile_id=profile_id,
        n_channels=model.n_ch,
        arch_id=ARCH_IDS[model.variant],
        input_shift=input_shift,
        shifts=tuple(shifts),
        default_alert_thresh=default_alert_thresh,
        filter_coeffs=np.asarray(filter_coeffs, dtype=np.int64),
        weights=tuple(weights),
        biases=tuple(biases),
    )
    validate(profile)
    return Export(profile=profile, scales=scales, score_scale=s_fc)
