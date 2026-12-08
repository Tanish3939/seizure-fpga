"""Fixtures for the Phase 4 tests: the synthetic dataset with its filtered cache."""

from __future__ import annotations

import pytest

from seizure.config import Config, load_config
from seizure.data.filtered import run_filter_golden

#: Short training for tests; the command runs the config's epochs and patience.
FAST = ("train.epochs_fp32=2", "train.early_stop_patience=1")


@pytest.fixture(scope="module")
def filtered(dataset, tmp_path_factory: pytest.TempPathFactory):
    """The synthetic dataset after ``seizure filter-golden``: filtered cache and shifts."""
    report = tmp_path_factory.mktemp("filter") / "phase3_filter.md"
    run_filter_golden(dataset.cfg, jobs=1, report_path=report)
    return dataset


@pytest.fixture(scope="module")
def fast_cfg(filtered) -> Config:
    """The synthetic dataset's config with short training (``FAST``)."""
    return load_config(filtered.config, list(FAST))
