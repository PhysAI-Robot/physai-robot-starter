"""Newton refuses Warp's CPU device. No GPU and no warp import: the check takes the module."""

from types import SimpleNamespace

import pytest

from physai.sim.newton.core import require_cuda


def _warp(is_cuda: bool) -> SimpleNamespace:
    return SimpleNamespace(get_device=lambda: SimpleNamespace(is_cuda=is_cuda))


def test_a_cpu_device_is_refused():
    with pytest.raises(RuntimeError, match="Newton needs a CUDA device"):
        require_cuda(_warp(is_cuda=False))


def test_a_cuda_device_is_accepted():
    require_cuda(_warp(is_cuda=True))
