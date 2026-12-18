"""Qwen4-35B-A3B through native LoRA: the served target set, refused modules, the vLLM-form export — no GPU."""

import ast
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForImageTextToText

from miles.backends.megatron_utils.lora.native.config import LoRAConfig
from miles.backends.megatron_utils.lora.native.hf_adapter import export_lora_hf_named
from miles.backends.megatron_utils.lora.native.lora import _attach_layer
from miles.backends.megatron_utils.lora.native.modules.linear import iter_adapters
from miles.backends.megatron_utils.lora.native.naming import ConverterNaming
from miles.backends.megatron_utils.lora.native.registry import MODEL_SPECS, resolve_adapter_targets
from miles.backends.megatron_utils.lora.native.spec.base import AttachContext
from miles.backends.megatron_utils.lora.native.spec.replicated_gdn import ReplicatedGDNSpec
from miles.backends.megatron_utils.megatron_to_hf import converter_model_name
from miles.backends.training_utils.checkpoint.adapter.adapter_exports import write_peft_adapter
from miles.backends.training_utils.checkpoint.adapter.key_mapping import (
    map_named_tensors_to_hf_keys,
    map_peft_keys_to_hf_keys,
)
from miles.backends.training_utils.checkpoint.adapter.parametrization import AdapterParametrization
from miles.utils.args.runtime import TrainerConfig
from miles.utils.hf_utils.weight_mapping import HfWeightMapping
from miles.utils.lora.hf_lora_targets import QWEN4_LORA_TARGETS, get_hf_lora_targets, resolve_hf_lora_targets
from miles.utils.lora.utils import get_adapter_target_modules, matches_lora_target
from tests.fast.backends.megatron_utils.lora.native.naming_stub import named
from tests.fast.fixtures.qwen4_fixtures import load_qwen4_config

_ROOT = Path(__file__).resolve().parents[6]
_FIXTURE_NAMES = _ROOT / "tests/fast/fixtures/qwen4_35b_a3b_weight_names.txt"
_LAYERS = "model.language_model.layers."
_PEFT = "base_model.model."
_ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
_GDN = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
_SHARED_EXPERT = ("gate_proj", "up_proj", "down_proj")


def _checkpoint_modules() -> list[str]:
    """Every module of the released checkpoint, mtp included, as _hf_modules lists them."""
    lines = _FIXTURE_NAMES.read_text().splitlines()
    return sorted(line.split()[0].removesuffix(".weight") for line in lines if line and not line.startswith("#"))


def _resolve(config: dict, targets: list[str], modules: list[str]):
    return resolve_adapter_targets(
        config, targets, hf_modules=modules, lora_type="canonical_lora", experts_shared_outer_loras=False
    )


def _served_modules(layer_types: list[str]) -> set[str]:
    served = set()
    for layer, kind in enumerate(layer_types):
        mixer = (
            [f"self_attn.{leaf}" for leaf in _ATTENTION]
            if kind == "full_attention"
            else [f"linear_attn.{leaf}" for leaf in _GDN]
        )
        served |= {f"{_LAYERS}{layer}.{module}" for module in mixer}
        served |= {f"{_LAYERS}{layer}.mlp.shared_expert.{leaf}" for leaf in _SHARED_EXPERT}
    return served


def test_qwen4_default_targets_are_the_served_set():
    config = load_qwen4_config()
    layer_types = config["text_config"]["layer_types"]
    modules = _checkpoint_modules()

    served = _resolve(config, resolve_hf_lora_targets(config), modules)

    assert set(served) == {f"{_LAYERS}*.{target}" for target in QWEN4_LORA_TARGETS}
    selected = {module for module in modules if any(matches_lora_target(module, target) for target in served)}
    assert layer_types.count("full_attention") == 10 and layer_types.count("linear_attention") == 30
    assert selected == _served_modules(layer_types)
    assert len(selected) == 10 * 4 + 30 * 5 + 40 * 3


@pytest.mark.parametrize(
    "target,named",
    [
        (
            "model.language_model.layers.*.attn_hyper_connection.input_mix_weight_down",
            "layers.0.attn_hyper_connection",
        ),
        ("model.language_model.layers.*.mlp_hyper_connection.block_inject_weight", "layers.0.mlp_hyper_connection"),
        ("model.language_model.hyper_connection_mixer.input_mix_weight_up", "hyper_connection_mixer"),
        ("model.language_model.layers.*.ple.key_proj", "layers.1.ple.key_proj"),
        ("model.language_model.layers.*.self_attn.indexer.index_qk_proj", "layers.11.self_attn.indexer"),
        ("mtp.layers.*.self_attn.q_proj", "mtp.layers.0.self_attn.q_proj"),
        ("mtp.fc_hidden", "mtp.fc_hidden"),
        ("model.language_model.layers.*.mlp.gate", "layers.0.mlp.gate"),
        ("model.language_model.layers.*.mlp.shared_expert_gate", "layers.0.mlp.shared_expert_gate"),
        ("model.language_model.layers.*.mlp.experts.gate_up_proj", "layers.0.mlp.experts.gate_up_proj"),
        ("model.language_model.layers.*.mlp.experts.down_proj", "layers.0.mlp.experts.down_proj"),
        ("lm_head", "lm_head"),
        # a bare leaf reaches the MTP layer's q_proj too
        ("q_proj", "mtp.layers.0.self_attn.q_proj"),
    ],
)
def test_qwen4_refuses_forbidden_targets(target, named):
    config = load_qwen4_config()
    with pytest.raises(ValueError, match=re.escape(named)):
        _resolve(config, [target], _checkpoint_modules())


def test_qwen4_text_config_resolves_the_same_spec():
    assert MODEL_SPECS["qwen4_moe_text"] is MODEL_SPECS["qwen4_moe"]


# a 2-layer Qwen4: layer 0 linear attention, layer 1 full attention
HIDDEN, HEADS, GROUPS, HEAD_DIM, RANK, ALPHA = 16, 4, 2, 4, 8, 16
K_HEADS, K_DIM, V_HEADS, V_DIM, SHARED = 2, 4, 4, 4, 8
_TINY_TEXT = dict(
    vocab_size=64,
    hidden_size=HIDDEN,
    num_hidden_layers=2,
    num_attention_heads=HEADS,
    num_key_value_heads=GROUPS,
    head_dim=HEAD_DIM,
    max_position_embeddings=64,
    num_experts=2,
    num_experts_per_tok=1,
    moe_intermediate_size=SHARED,
    shared_expert_intermediate_size=SHARED,
    layer_types=["linear_attention", "full_attention"],
    linear_num_key_heads=K_HEADS,
    linear_key_head_dim=K_DIM,
    linear_num_value_heads=V_HEADS,
    linear_value_head_dim=V_DIM,
)


def _tiny_hf_config():
    return AutoConfig.for_model(
        "qwen4_moe",
        text_config=_TINY_TEXT,
        vision_config=dict(
            depth=1,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            out_hidden_size=HIDDEN,
            num_position_embeddings=16,
            patch_size=2,
            temporal_patch_size=1,
            spatial_merge_size=1,
        ),
    )


class _TELinear(nn.Module):
    """A Megatron TE linear: returns ``(out, bias)`` and carries the TP markers."""

    def __init__(self, out_features, in_features, partition_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.weight.tensor_model_parallel, self.weight.partition_dim = True, partition_dim

    def forward(self, x):
        return x @ self.weight.t(), None


class _ReplicatedGDN(nn.Module):
    """``ReplicatedGatedDeltaNet``'s projections (plain ``nn.Linear``s, no TP markers) around a CPU stand-in mixer.

    The real forward needs the fla kernels; this one feeds every projection into the output the same way.
    """

    def __init__(self):
        super().__init__()
        self.key_dim, self.value_dim = K_HEADS * K_DIM, V_HEADS * V_DIM
        self.in_proj_qkv = nn.Linear(HIDDEN, 2 * self.key_dim + self.value_dim, bias=False)
        self.in_proj_z = nn.Linear(HIDDEN, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(HIDDEN, V_HEADS, bias=False)
        self.in_proj_a = nn.Linear(HIDDEN, V_HEADS, bias=False)
        self.out_proj = nn.Linear(self.value_dim, HIDDEN, bias=False)

    def forward(self, hidden_states):
        query, key, value = torch.split(
            self.in_proj_qkv(hidden_states), [self.key_dim, self.key_dim, self.value_dim], dim=-1
        )
        gate = (self.in_proj_b(hidden_states).sigmoid() * self.in_proj_a(hidden_states)).repeat_interleave(V_DIM, -1)
        mixed = value * gate + (query * key).sum(-1, keepdim=True)
        return self.out_proj(mixed * torch.sigmoid(self.in_proj_z(hidden_states)))


def _gdn_attention():
    attention = nn.Module()
    attention.linear_attn = _ReplicatedGDN()
    return attention


def _full_attention():
    """``Qwen38NextAttention``: MCore's fused gated-query linear_qkv and linear_proj, plus the QSA indexer."""
    attention = nn.Module()
    q_rows = HEADS * HEAD_DIM * 2
    attention.linear_qkv = _TELinear(q_rows + 2 * GROUPS * HEAD_DIM, HIDDEN, partition_dim=0)
    attention.linear_proj = _TELinear(HIDDEN, HEADS * HEAD_DIM, partition_dim=1)
    attention.num_attention_heads_per_partition = HEADS
    attention.num_query_groups_per_partition = GROUPS
    attention.hidden_size_per_attention_head = HEAD_DIM
    attention.indexer = nn.Module()
    attention.indexer.index_qk_proj = nn.Linear(HIDDEN, 8, bias=False)
    return attention


def _moe():
    moe = nn.Module()
    moe.router = nn.Module()
    moe.router.weight = nn.Parameter(torch.randn(2, HIDDEN))
    moe.shared_experts = nn.Module()
    moe.shared_experts.linear_fc1 = _TELinear(2 * SHARED, HIDDEN, partition_dim=0)
    moe.shared_experts.linear_fc2 = _TELinear(HIDDEN, SHARED, partition_dim=1)
    moe.shared_experts.gate_weight = nn.Parameter(torch.randn(1, HIDDEN))
    return moe


def _layer(layer_number, attention):
    layer = nn.Module()
    layer.layer_number, layer.self_attention, layer.mlp = layer_number, attention, _moe()
    return layer


def _context(hf_config, targets):
    backend = SimpleNamespace(
        kv_channels=HEAD_DIM, hidden_size=HIDDEN, num_attention_heads=HEADS, num_query_groups=GROUPS
    )
    args = TrainerConfig.model_construct(backend=backend, hf_checkpoint="unused")
    hf_names = HfWeightMapping.from_config(hf_config).parameter_names
    model_name = converter_model_name(SimpleNamespace(model_name=None), hf_config)
    return AttachContext(
        lora=LoRAConfig(rank=RANK, alpha=ALPHA, dropout=0.0, target_modules=tuple(targets)),
        transformer_config=SimpleNamespace(
            hidden_size=HIDDEN,
            sequence_parallel=False,
            attention_output_gate=True,
            gated_linear_unit=True,
            num_query_groups=GROUPS,
            context_parallel_size=1,
        ),
        tp_size=1,
        tp_rank=0,
        # the raw-mode converter names the adapters, as in a run
        naming=ConverterNaming(args, model_name, 1, hf_names.__contains__),
    )


def _tiny_model(hf_config):
    targets = resolve_hf_lora_targets(hf_config.to_dict())
    model = nn.Module()
    model.layers = nn.ModuleList([_layer(1, _gdn_attention()), _layer(2, _full_attention())])
    spec = MODEL_SPECS["qwen4_moe"]
    context = _context(hf_config, targets)
    spec.validate(context)
    for layer in model.layers:
        _attach_layer(layer, spec, context)
    return model, targets


def test_qwen4_export_keys_vllm_form(tmp_path):
    hf_config = _tiny_hf_config()
    model, targets = _tiny_model(hf_config)
    named = export_lora_hf_named(iter_adapters([model]), dtype=torch.float32)
    layout = get_hf_lora_targets(hf_config.to_dict())
    weights, fused_groups = map_named_tensors_to_hf_keys(named, map_peft_keys_to_hf_keys, layout)
    assert not fused_groups
    parametrization = AdapterParametrization(
        base_model="tiny-qwen4",
        lora_rank=RANK,
        lora_alpha=ALPHA,
        lora_type="canonical_lora",
        target_modules=tuple(get_adapter_target_modules(dict(named))),
        experts_shared_outer_loras=False,
    )
    write_peft_adapter(tmp_path, weights, parametrization, layout, lora_dropout=0.0)
    exported = load_file(str(tmp_path / "adapter_model.safetensors"))

    modules = [f"0.linear_attn.{leaf}" for leaf in _GDN] + [f"1.self_attn.{leaf}" for leaf in _ATTENTION]
    modules += [f"{layer}.mlp.shared_expert.{leaf}" for layer in (0, 1) for leaf in _SHARED_EXPERT]
    assert set(exported) == {
        f"{_PEFT}{_LAYERS}{module}.lora_{factor}.weight" for module in modules for factor in ("A", "B")
    }
    assert f"{_PEFT}{_LAYERS}0.linear_attn.in_proj_qkv.lora_A.weight" in exported
    assert f"{_PEFT}{_LAYERS}1.self_attn.q_proj.lora_B.weight" in exported
    assert f"{_PEFT}{_LAYERS}0.mlp.shared_expert.down_proj.lora_A.weight" in exported

    with torch.device("meta"):
        hf_model = AutoModelForImageTextToText.from_config(hf_config, attn_implementation="eager")
    hf_shapes = {name: tuple(param.shape) for name, param in hf_model.named_parameters()}
    for module in modules:
        out_features, in_features = hf_shapes[f"{_LAYERS}{module}.weight"]
        assert exported[f"{_PEFT}{_LAYERS}{module}.lora_A.weight"].shape == (RANK, in_features), module
        assert exported[f"{_PEFT}{_LAYERS}{module}.lora_B.weight"].shape == (out_features, RANK), module


def test_replicated_gdn_spec_names_the_real_layers_linears():
    """The spec's hosts are the plain ``nn.Linear``s ``ReplicatedGatedDeltaNet.__init__`` builds."""
    source = (_ROOT / "miles_plugins/models/qwen3_8_next/gdn.py").read_text()
    init = next(
        node
        for cls in ast.walk(ast.parse(source))
        if isinstance(cls, ast.ClassDef) and cls.name == "ReplicatedGatedDeltaNet"
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )
    linears = {
        target.attr
        for node in ast.walk(init)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "nn.Linear"
        for target in node.targets
        if isinstance(target, ast.Attribute)
    }
    assert linears == set(_GDN) == set(ReplicatedGDNSpec.supported_targets)


def _gdn_context(prefix):
    context = AttachContext(
        lora=LoRAConfig(rank=RANK, alpha=ALPHA, dropout=0.0, target_modules=None),
        transformer_config=SimpleNamespace(hidden_size=HIDDEN, sequence_parallel=True, context_parallel_size=1),
        tp_size=1,
        tp_rank=0,
        naming=None,
    )
    return named(context, prefix)


def test_replicated_gdn_lora_zero_init_is_identity():
    torch.manual_seed(0)
    attention = _gdn_attention()
    gdn = attention.linear_attn
    inputs = torch.randn(3, 5, HIDDEN)
    with torch.no_grad():
        before = gdn(inputs)

    assert ReplicatedGDNSpec().attach(attention, None, _gdn_context(f"{_LAYERS}0.linear_attn.")) == len(_GDN)
    adapters = [getattr(gdn, f"lora_{leaf}_adapter") for leaf in _GDN]
    # the block gathers the sequence itself, so its adapters run without SP
    assert all(not adapter.context.sequence_parallel for adapter in adapters)
    with torch.no_grad():
        assert torch.equal(gdn(inputs), before)
        for adapter in adapters:
            for name, parameter in adapter.named_parameters():
                if name.endswith("_B"):
                    parameter.normal_()
        assert not torch.equal(gdn(inputs), before)
