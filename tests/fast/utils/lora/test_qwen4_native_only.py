"""Qwen4 LoRA boots only on native LoRA with targets its spec serves, refused in argument validation."""

from argparse import Namespace

import pytest
from transformers import AutoConfig

from miles.backends.megatron_utils.lora.native import registry as native_registry
from miles.utils.lora import arguments as lora_arguments
from miles.utils.lora.utils import matches_lora_target
from tests.fast.fixtures.qwen4_fixtures import load_qwen4_config


def _qwen4_args(monkeypatch, **overrides):
    config = AutoConfig.for_model(**load_qwen4_config())
    monkeypatch.setattr(lora_arguments, "load_hf_config", lambda path: config)
    monkeypatch.setattr(lora_arguments, "validate_multi_lora_args", lambda args: setattr(args, "multi_lora", True))
    fields = dict(
        train_backend="megatron",
        megatron_to_hf_mode="raw",
        hf_checkpoint="/hf",
        target_modules="attn,mlp",
        exclude_modules=None,
        lora_rank=8,
        lora_alpha=16.0,
        lora_adapter_path=None,
        lora_type="canonical_lora",
        experts_shared_outer_loras=False,
        lora_adapter_convert_save=None,
        debug_rollout_only=False,
        entry="serve",
    )
    return Namespace(**(fields | overrides)), config


def test_qwen4_raw_attn_mlp_boots_on_exactly_the_served_modules(monkeypatch):
    args, config = _qwen4_args(monkeypatch)
    lora_arguments.validate_lora_args(args)
    modules = lora_arguments._hf_modules(config)
    selected = {m for m in modules if any(matches_lora_target(m, t) for t in args.hf_lora_targets)}
    assert len(selected) == 10 * 4 + 30 * 5 + 40 * 3 == 310
    assert all(m.startswith("model.language_model.layers.") for m in selected)


def test_qwen4_refuses_bridge_mode_at_boot(monkeypatch):
    args, _ = _qwen4_args(monkeypatch, megatron_to_hf_mode="bridge")
    with pytest.raises(ValueError, match="--megatron-to-hf-mode raw"):
        lora_arguments.validate_lora_args(args)


def test_qwen4_refuses_the_unembed_target_at_boot(monkeypatch):
    args, _ = _qwen4_args(monkeypatch, target_modules="attn,mlp,unembed")
    with pytest.raises(ValueError, match="lm_head"):
        lora_arguments.validate_lora_args(args)


def test_qwen4_native_errors_name_no_bridge_remedy():
    config = load_qwen4_config()
    modules = ["model.language_model.layers.0.mlp.experts.gate_up_proj"]
    with pytest.raises(ValueError) as refused:
        native_registry.resolve_adapter_targets(
            config, modules, hf_modules=modules, lora_type="canonical_lora", experts_shared_outer_loras=False
        )
    assert "bridge" not in str(refused.value)
    with pytest.raises(AssertionError) as wrong_type:
        native_registry.resolve_adapter_targets(
            config, modules, hf_modules=modules, lora_type="lora", experts_shared_outer_loras=False
        )
    assert "bridge" not in str(wrong_type.value)
