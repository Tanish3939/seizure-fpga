"""Fine-tuning on a patient's own labelled data (SPEC.md, Task 6.3).

Stages B1 and B2 start from the patient's stage-A model in FP32 (the base model after
AdaBN) and retrain only ``personalize.finetune_layers``:

1. **FP32.** Every other parameter is frozen and every BatchNorm layer stays in eval mode,
   so the statistics AdaBN estimated do not move. Phase 4's training loop
   (:func:`~seizure.train.train_fp32.fit`) runs ``personalize.ft_epochs`` epochs at
   ``personalize.ft_lr`` with its class-balanced sampler and augmentation, early stopping
   on the window AUC of the most recent labelled block and the best epoch kept.
2. **QAT.** The model is folded and quantised after training on the calibration windows
   (:func:`~seizure.personalize.adabn.ptq_model`, as stage A), then the folded layers that
   hold the fine-tuned parameters train for ``personalize.ft_qat_epochs`` epochs at
   ``train.lr_qat`` with the activation scales fixed. The best QAT epoch by the same
   early-stopping AUC is kept, as in Phase 5 (D54): every profile is a QAT model. The
   AUC right after quantisation is recorded.
3. **Export** (Task 5.4).

Layers (``finetune_layers``): ``fc`` is the classifier; ``conv3_affine`` the affine
parameters of conv3's BatchNorm; ``conv3`` conv3's convolution and that affine. Folding
moves BatchNorm's affine into conv3's weights and biases (N8), so in QAT both conv3
choices train conv3's folded weights and biases.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from seizure.config import Config
from seizure.data.labels import PREICTAL
from seizure.models.cnn import SeizureNet1D
from seizure.models.export import Export, export_profile
from seizure.models.qcnn import QuantSeizureNet
from seizure.personalize.adabn import ptq_model
from seizure.train.train_fp32 import FitResult, FoldSeeds, fit, predict

__all__ = [
    "FP32_PARAMETERS",
    "QAT_PARAMETERS",
    "FineTuned",
    "FrozenNorms",
    "finetune",
    "freeze_except",
]

#: The FP32 parameters each ``finetune_layers`` entry trains.
FP32_PARAMETERS: dict[str, tuple[str, ...]] = {
    "fc": ("fc.weight", "fc.bias"),
    "conv3": ("conv3.conv.weight", "conv3.conv.bias", "conv3.bn.weight", "conv3.bn.bias"),
    "conv3_affine": ("conv3.bn.weight", "conv3.bn.bias"),
}
#: The folded, quantised parameters that hold them in the QAT pass.
QAT_PARAMETERS: dict[str, tuple[str, ...]] = {
    "fc": ("fc.weight", "fc.bias"),
    "conv3": ("convs.2.weight", "convs.2.bias"),
    "conv3_affine": ("convs.2.weight", "convs.2.bias"),
}


class FrozenNorms(nn.Module):
    """``model`` with every BatchNorm layer held in eval mode, whatever mode the wrapper
    is set to: fine-tuning uses and keeps the running statistics."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def train(self, mode: bool = True) -> FrozenNorms:
        super().train(mode)
        for m in self.model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def freeze_except(model: nn.Module, names: Sequence[str]) -> tuple[str, ...]:
    """Let only the parameters ``names`` train; returns them sorted."""
    params = dict(model.named_parameters())
    missing = sorted(set(names) - set(params))
    if missing:
        raise ValueError(f"the model has no parameter(s) {missing}")
    keep = set(names)
    for name, p in params.items():
        p.requires_grad_(name in keep)
    return tuple(sorted(keep))


def _names(table: dict[str, tuple[str, ...]], layers: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted({name for layer in layers for name in table[layer]}))


@dataclass
class FineTuned:
    """A fine-tuned model in FP32 and quantised, its profile, and how it was reached."""

    model: SeizureNet1D = field(repr=False)
    quant: QuantSeizureNet = field(repr=False)
    export: Export = field(repr=False)
    fp32: FitResult
    qat: FitResult
    ptq_val_auc: float  # right after post-training quantisation, before QAT
    trainable: tuple[str, ...]
    qat_trainable: tuple[str, ...]

    def summary(self) -> dict[str, Any]:
        """What ``metrics.json`` records about the fine-tuning."""
        return {
            "trainable": list(self.trainable),
            "qat_trainable": list(self.qat_trainable),
            "fp32": _fit_summary(self.fp32),
            "ptq_val_auc": self.ptq_val_auc,
            "qat": _fit_summary(self.qat),
        }


def _fit_summary(result: FitResult) -> dict[str, Any]:
    return {
        "epochs_run": result.epochs_run,
        "best_epoch": result.best_epoch,
        "best_val_auc": result.best_val_auc,
        "history": result.history,
    }


def finetune(
    model_fp32: SeizureNet1D,
    train_ds: Any,
    val_ds: Any,
    calib_windows: torch.Tensor | Sequence[torch.Tensor],
    cfg: Config,
    *,
    seeds: FoldSeeds,
    qat_seeds: FoldSeeds,
    profile_id: int,
    input_shift: int,
    filter_coeffs: Any,
    log_prefix: str = "",
) -> FineTuned:
    """Fine-tune a copy of ``model_fp32`` (see the module docstring) and export it.

    ``train_ds`` holds the labelled windows to train on, with augmentation; ``val_ds`` the
    early-stopping windows (the most recent labelled block); ``calib_windows`` the x8
    calibration windows that fix the activation scales. ``seeds`` and ``qat_seeds`` seed
    the two samplers. ``model_fp32`` is not changed. The caller seeds torch and sets the
    thread count, as for any training.
    """
    layers = tuple(cfg.personalize.finetune_layers)
    model = copy.deepcopy(model_fp32).eval()
    trainable = freeze_except(model, _names(FP32_PARAMETERS, layers))
    fp32 = fit(
        FrozenNorms(model),
        train_ds,
        val_ds,
        cfg,
        sampler_seed=seeds.sampler,
        log_prefix=log_prefix,
        epochs=cfg.personalize.ft_epochs,
        lr=cfg.personalize.ft_lr,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(True)

    quant = ptq_model(model, calib_windows)
    qat_trainable = freeze_except(quant, _names(QAT_PARAMETERS, layers))
    target = np.asarray(val_ds.labels) == PREICTAL
    ptq_scores, _ = predict(quant, val_ds)
    ptq_auc = float(roc_auc_score(target, ptq_scores))
    qat = fit(
        quant,
        train_ds,
        val_ds,
        cfg,
        sampler_seed=qat_seeds.sampler,
        log_prefix=log_prefix,
        epochs=cfg.personalize.ft_qat_epochs,
        lr=cfg.train.lr_qat,
    )
    quant.eval()
    for p in quant.parameters():
        p.requires_grad_(True)
    export = export_profile(
        quant,
        profile_id=profile_id,
        input_shift=input_shift,
        filter_coeffs=filter_coeffs,
        default_alert_thresh=0,
        window=cfg.data.window_samples,
    )
    return FineTuned(
        model=model,
        quant=quant,
        export=export,
        fp32=fp32,
        qat=qat,
        ptq_val_auc=ptq_auc,
        trainable=trainable,
        qat_trainable=qat_trainable,
    )
