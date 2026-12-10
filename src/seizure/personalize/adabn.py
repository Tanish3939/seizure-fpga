"""AdaBN and power-of-two post-training quantisation (SPEC.md, Task 6.1).

Stage A of the personalisation protocol adapts the cross-patient FP32 base model to a new
patient with unlabelled data only:

1. :func:`adabn` re-estimates every BatchNorm layer's running mean and variance on the
   patient's first ``personalize.adabn_minutes`` of settled recording. The weights stay
   as they are.
2. The adapted model is folded (N8) and quantised without training: :func:`ptq_model`
   gives every activation the power-of-two scale that covers its largest value on the
   calibration windows (``personalize.calib_minutes``), and :func:`ptq_export` exports
   the profile (Task 5.4).

Weights keep Phase 5's per-tensor power-of-two scales from their largest magnitude, so a
post-training profile differs from a QAT profile only in how the numbers were reached.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Sequence
from typing import Any

import torch
from torch import nn

from seizure.models.cnn import SeizureNet1D
from seizure.models.export import Export, export_profile
from seizure.models.fold_bn import fold as fold_bn
from seizure.models.qcnn import QuantSeizureNet, calibrate_max_abs

__all__ = ["CALIB_CHUNK", "adabn", "batches_of", "ptq_export", "ptq_model"]

#: Windows per forward pass when calibration windows arrive as one tensor.
CALIB_CHUNK = 4096


@torch.no_grad()
def adabn(model_fp32: SeizureNet1D, windows: torch.Tensor) -> SeizureNet1D:
    """A copy of ``model_fp32`` whose BatchNorm running statistics are those of ``windows``.

    Every BatchNorm layer's statistics are reset, then ``windows`` (x8 values as float32,
    ``[n, channels, samples]``, n at least 2) pass once through the copy in training mode
    with no gradient, as one batch. With the momentum set to a cumulative average for that
    pass, each running mean and variance becomes exactly the batch's statistics, every
    layer seeing the layers before it already normalised by theirs. The copy is returned
    in eval mode; ``model_fp32`` is not changed.
    """
    if windows.ndim != 3 or windows.shape[0] < 2:
        raise ValueError(
            f"AdaBN needs a batch [n, channels, samples] of at least 2 windows, got "
            f"{tuple(windows.shape)}"
        )
    adapted = copy.deepcopy(model_fp32)
    norms = [m for m in adapted.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not norms:
        raise ValueError("the model has no BatchNorm layers to adapt")
    momenta = [bn.momentum for bn in norms]
    for bn in norms:
        bn.reset_running_stats()
        bn.momentum = None  # cumulative average: one batch gives exactly its statistics
    adapted.train()
    try:
        adapted(windows)
    finally:
        for bn, momentum in zip(norms, momenta, strict=True):
            bn.momentum = momentum
    return adapted.eval()


def batches_of(
    windows: torch.Tensor | Sequence[torch.Tensor] | Iterable[torch.Tensor],
) -> Sequence[torch.Tensor]:
    """Calibration windows as a sequence of batches, which calibration reads once per
    layer: a tensor ``[n, channels, samples]`` is cut into :data:`CALIB_CHUNK` windows at
    a time; a sequence of batches is used as it is (it may build each batch when read);
    any other iterable is read into a list."""
    if isinstance(windows, torch.Tensor):
        if windows.ndim != 3 or windows.shape[0] == 0:
            raise ValueError(f"expected windows [n, channels, samples], got {tuple(windows.shape)}")
        return list(torch.split(windows, CALIB_CHUNK))
    batches = windows if isinstance(windows, Sequence) else list(windows)
    if len(batches) == 0:
        raise ValueError("no calibration windows")
    return batches


def ptq_model(
    model_fp32: SeizureNet1D,
    calib_windows: torch.Tensor | Sequence[torch.Tensor],
    *,
    weight_bits: int = 8,
    act_bits: int = 8,
) -> QuantSeizureNet:
    """``model_fp32`` folded (N8) and quantised after training: per-tensor power-of-two
    weight scales from the largest weights, and activation scales from the largest
    activations on ``calib_windows`` (:func:`seizure.models.qcnn.calibrate_max_abs`). In
    eval mode."""
    quant = QuantSeizureNet(fold_bn(model_fp32.eval()), weight_bits, act_bits)
    calibrate_max_abs(quant, batches_of(calib_windows))
    return quant.eval()


def ptq_export(
    model_fp32: SeizureNet1D,
    calib_windows: torch.Tensor | Sequence[torch.Tensor],
    *,
    profile_id: int,
    input_shift: int,
    filter_coeffs: Any,
    window: int,
    default_alert_thresh: int = 0,
) -> Export:
    """The H4 profile of ``model_fp32`` after post-training quantisation on
    ``calib_windows`` (:func:`ptq_model`), with the export of Task 5.4.

    Returns the :class:`~seizure.models.export.Export`: its ``profile`` is the
    :class:`~seizure.golden.blob.Profile`, and it also carries the scales the golden
    model's integer scores relate to.
    """
    quant = ptq_model(model_fp32, calib_windows)
    return export_profile(
        quant,
        profile_id=profile_id,
        input_shift=input_shift,
        filter_coeffs=filter_coeffs,
        default_alert_thresh=default_alert_thresh,
        window=window,
    )
