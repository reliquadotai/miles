"""Fixed Triton launch configs for the fla kernels of the Qwen3.8-Next (Qwen4) GDN; CUDA only.

fla autotunes its causal conv and gated-norm kernels per packed length, so every batch of a new length times all their
configs again. On H200 the same config won at every length measured, so it is pinned here.
"""

import logging

logger = logging.getLogger(__name__)

# kernel name -> (tile kwargs, num_warps)
LAUNCH_CONFIGS = {
    "causal_conv1d_fwd_kernel": ({"BD": 64}, 4),
    "causal_conv1d_bwd_kernel": ({"BD": 32}, 4),
    "layer_norm_gated_fwd_kernel": ({"BT": 32}, 4),
    "layer_norm_gated_bwd_kernel": ({"BT": 32}, 16),
}


def _find_autotuner(kernel):
    """The autotuner under a kernel's decorators (fla wraps it in ``triton.heuristics``), or None."""
    while kernel is not None and not hasattr(kernel, "configs"):
        kernel = getattr(kernel, "fn", None)
    return kernel


def pin_launch_configs(kernels: dict[str, object]) -> None:
    """Leave each kernel of ``LAUNCH_CONFIGS`` its one config: Triton then launches it without timing anything. A kernel
    that does not offer that config keeps its autotuning."""
    for name, (tile, num_warps) in LAUNCH_CONFIGS.items():
        autotuner = _find_autotuner(kernels.get(name))
        configs = [c for c in getattr(autotuner, "configs", ()) if c.kwargs == tile and c.num_warps == num_warps]
        if configs:
            autotuner.configs = configs[:1]
        else:
            logger.warning(f"fla's {name} has no config {tile} with {num_warps} warps: it stays autotuned")


def pin_fla_launch_configs() -> None:
    # fla is optional: only a CUDA run that builds a GDN reaches this
    from fla.modules import fused_norm_gate
    from fla.modules.conv.triton import kernels as conv_kernels

    pin_launch_configs({**vars(conv_kernels), **vars(fused_norm_gate)})
