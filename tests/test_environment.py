"""The environment from `make setup` matches the spec's toolchain: Python 3.11 and host packages."""

from __future__ import annotations

import importlib
import sys

import pytest

HOST_MODULES = [
    "numpy",
    "scipy",
    "pandas",
    "pyedflib",
    "numba",
    "torch",
    "brevitas",
    "sklearn",
    "yaml",
    "pydantic",
    "matplotlib",
    "tqdm",
    "xdist",
]


def test_python_is_311() -> None:
    assert sys.version_info[:2] == (3, 11)


@pytest.mark.parametrize("module", HOST_MODULES)
def test_host_package_imports(module: str) -> None:
    importlib.import_module(module)


def test_major_versions() -> None:
    import pydantic
    import torch

    assert torch.__version__.split(".")[0] == "2"
    assert pydantic.VERSION.split(".")[0] == "2"


def test_brevitas_works_with_the_locked_torch() -> None:
    # Smoke test only: Phase 5 builds and tests the real QAT model.
    import torch
    from brevitas.nn import QuantConv1d

    conv = QuantConv1d(4, 16, kernel_size=7, stride=2, padding=3, bias=True)
    assert conv(torch.zeros(1, 4, 512)).shape == (1, 16, 256)
