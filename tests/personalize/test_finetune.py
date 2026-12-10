"""Fine-tuning the last layers on a patient's labelled windows (SPEC.md, Task 6.3)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from seizure.config import load_config
from seizure.data.labels import INTERICTAL, PREICTAL
from seizure.personalize.adabn import adabn, ptq_export
from seizure.personalize.finetune import FrozenNorms, finetune, freeze_except
from seizure.train.train_fp32 import FoldSeeds
from seizure.train.train_qat import profile_coeffs

SHORT = (
    "personalize.ft_epochs=3",
    "personalize.ft_qat_epochs=1",
    "train.early_stop_patience=2",
    "train.batch_size=32",
)


class Windows:
    """Labelled x8 windows in memory, read as :func:`seizure.train.train_fp32.fit` reads."""

    def __init__(self, x: torch.Tensor, labels: np.ndarray) -> None:
        self.x = x
        self.labels = labels.astype(np.int64)

    def __len__(self) -> int:
        return int(self.labels.size)

    def batch(self, index: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        index = np.asarray(index, dtype=np.int64)
        return self.x[torch.from_numpy(index)], torch.from_numpy(self.labels[index])


def _labelled(seed: int, n: int = 96) -> Windows:
    """Noise, with a 16 Hz rhythm in the preictal half."""
    rng = np.random.default_rng(seed)
    labels = np.where(np.arange(n) % 2 == 0, PREICTAL, INTERICTAL)
    t = np.arange(512) / 256.0
    x = rng.normal(0.0, 20.0, (n, 4, 512))
    x[labels == PREICTAL] += 50.0 * np.sin(2 * np.pi * 16.0 * t)
    x = np.clip(np.rint(x), -128, 127).astype(np.float32)
    return Windows(torch.from_numpy(x), labels)


def test_freeze_except() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Linear(3, 2))
    assert freeze_except(model, ["1.weight", "1.bias"]) == ("1.bias", "1.weight")
    assert [n for n, p in model.named_parameters() if p.requires_grad] == ["1.weight", "1.bias"]
    with pytest.raises(ValueError, match="no parameter"):
        freeze_except(model, ["2.weight"])


def test_frozen_norms_keep_batchnorm_in_eval_mode(make_fp32) -> None:
    wrapped = FrozenNorms(make_fp32("v1", 4))
    wrapped.train()
    assert wrapped.training and wrapped.model.conv1.conv.training
    assert not any(block.bn.training for block in wrapped.model.blocks)
    x = _labelled(1).x[:8]
    before = wrapped.model.conv1.bn.running_mean.clone()
    out = wrapped(x)
    assert torch.equal(wrapped.model.conv1.bn.running_mean, before)
    torch.testing.assert_close(out, wrapped.model.eval()(x))


def test_fine_tuning_the_classifier_moves_only_the_classifier(
    make_fp32, default_config_path
) -> None:
    cfg = load_config(default_config_path, list(SHORT))
    assert tuple(cfg.personalize.finetune_layers) == ("fc",)
    start = adabn(make_fp32("v1", 4, seed=5), _labelled(2).x)
    before = {k: v.clone() for k, v in start.state_dict().items()}
    calib = [_labelled(3).x]
    seeds, qat_seeds = FoldSeeds(1, 2, 3, 4), FoldSeeds(5, 6, 7, 8)
    torch.manual_seed(0)
    tuned = finetune(
        start,
        _labelled(4),
        _labelled(5),
        calib,
        cfg,
        seeds=seeds,
        qat_seeds=qat_seeds,
        profile_id=1102,
        input_shift=3,
        filter_coeffs=profile_coeffs(cfg),
    )
    for k, v in start.state_dict().items():  # the starting model is untouched
        assert torch.equal(v, before[k]), k
    after = tuned.model.state_dict()
    changed = {k for k, v in before.items() if not torch.equal(after[k], v)}
    assert changed and changed <= {"fc.weight", "fc.bias"}  # BatchNorm statistics included
    assert tuned.trainable == ("fc.bias", "fc.weight")
    assert tuned.qat_trainable == ("fc.bias", "fc.weight")
    assert 1 <= tuned.fp32.epochs_run <= 3 and tuned.qat.epochs_run == 1
    # The convolutions quantise as stage A's do: same model, same calibration windows.
    stage_a = ptq_export(
        start,
        calib,
        profile_id=1101,
        input_shift=3,
        filter_coeffs=profile_coeffs(cfg),
        window=cfg.data.window_samples,
    ).profile
    profile = tuned.export.profile
    assert profile.profile_id == 1102 and profile.shifts == stage_a.shifts
    for i in range(3):
        np.testing.assert_array_equal(profile.weights[i], stage_a.weights[i])
        np.testing.assert_array_equal(profile.biases[i], stage_a.biases[i])
    summary = tuned.summary()
    assert set(summary) == {"trainable", "qat_trainable", "fp32", "ptq_val_auc", "qat"}
