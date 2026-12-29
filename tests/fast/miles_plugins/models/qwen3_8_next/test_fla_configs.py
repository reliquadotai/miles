import logging
from types import SimpleNamespace

import pytest

from miles_plugins.models.qwen3_8_next.fla_configs import LAUNCH_CONFIGS, pin_launch_configs


def _kernel(tile_name: str, tiles: list[int], warps: list[int]) -> SimpleNamespace:
    """A kernel as fla decorates it: ``heuristics(autotune(jit))``."""
    configs = [SimpleNamespace(kwargs={tile_name: tile}, num_warps=w) for tile in tiles for w in warps]
    return SimpleNamespace(fn=SimpleNamespace(configs=configs, fn=SimpleNamespace()))


def _fla_kernels() -> dict[str, SimpleNamespace]:
    return {name: _kernel(next(iter(tile)), [16, 32, 64], [4, 8, 16]) for name, (tile, _) in LAUNCH_CONFIGS.items()}


def test_each_kernel_keeps_only_its_pinned_config() -> None:
    kernels = _fla_kernels() | {"other_kernel": _kernel("BT", [16, 32], [4])}
    pin_launch_configs(kernels)
    for name, (tile, warps) in LAUNCH_CONFIGS.items():
        (config,) = kernels[name].fn.configs
        assert (config.kwargs, config.num_warps) == (tile, warps)
    assert len(kernels["other_kernel"].fn.configs) == 2


def test_a_kernel_without_the_pinned_config_stays_autotuned(caplog: pytest.LogCaptureFixture) -> None:
    kernels = _fla_kernels()
    kernels["causal_conv1d_fwd_kernel"] = _kernel("BD", [128], [4, 8])
    del kernels["causal_conv1d_bwd_kernel"]
    with caplog.at_level(logging.WARNING):
        pin_launch_configs(kernels)
    assert len(kernels["causal_conv1d_fwd_kernel"].fn.configs) == 2
    assert [r.getMessage().split()[1] for r in caplog.records] == [
        "causal_conv1d_fwd_kernel",
        "causal_conv1d_bwd_kernel",
    ]
