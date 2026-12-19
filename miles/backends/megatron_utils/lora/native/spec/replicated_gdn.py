"""Native-LoRA spec for the replicated GatedDeltaNet mixer layers (``linear_attn``) of Qwen3.8-Next / Qwen4."""

from __future__ import annotations

import torch.nn as nn

from miles.backends.megatron_utils.lora.native.modules.linear import LoRAReplicatedPlainLinear
from miles.backends.megatron_utils.lora.native.spec import layout as L
from miles.backends.megatron_utils.lora.native.spec.base import AttachContext, ProjectionSpec, ShardLayout
from miles.backends.megatron_utils.lora.native.spec.layout import ModuleLayout, ProjectionBinding, attach_layout

REPLICATED_GDN_PROJECTIONS = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")


class ReplicatedGDNSpec:
    """One adapter per HF projection on ``ReplicatedGatedDeltaNet``'s plain ``nn.Linear``s.

    Every TP rank holds the whole GDN and runs it on the gathered sequence, so the adapters are
    replicated and run without SP. Each projection exports under its own HF name, with no component split.
    """

    name = "replicated_gdn"
    hf_block = "linear_attn"
    supported_targets = frozenset(REPLICATED_GDN_PROJECTIONS)
    layout = ModuleLayout(
        name="replicated_gdn",
        full_sequence=True,
        singles=tuple(
            ProjectionBinding(
                projection=ProjectionSpec(leaf, leaf.removeprefix("in_proj_"), ShardLayout.REPLICATED),
                module_attr=leaf,
                in_dim=L.host_in_local(leaf),
                out_dim=L.host_out_local(leaf),
                adapter_attr=f"lora_{leaf}_adapter",
                adapter_class=LoRAReplicatedPlainLinear,
            )
            for leaf in REPLICATED_GDN_PROJECTIONS
        ),
    )

    def attach(self, block: nn.Module, layer: nn.Module, context: AttachContext) -> int:
        if not hasattr(block, "linear_attn"):  # config-access-exempt: only GDN mixer layers carry linear_attn
            return 0
        L.assert_no_slots_under_cp_relayout(context)
        return attach_layout(block.linear_attn, self.layout, layer, context)

    def served_targets(self, modules: list[str], hf_targets: list[str]) -> list[str]:
        del modules
        return list(hf_targets)
