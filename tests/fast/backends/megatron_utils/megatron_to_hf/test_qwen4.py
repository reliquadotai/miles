from types import SimpleNamespace

import pytest
import torch

from miles.backends.megatron_utils.megatron_to_hf import convert_to_hf_names, converter_model_name
from miles.backends.megatron_utils.megatron_to_hf.qwen3_8_next import convert_qwen3_8_next_to_hf
from miles.utils.args.runtime import TrainerConfig
from tests.fast.fixtures.qwen4_fixtures import (
    load_qwen4_config,
    load_qwen4_hf_names,
    megatron_layer_names,
    ple_layer_index,
)

_CONFIG = load_qwen4_config()["text_config"]
_MODEL_TYPE = load_qwen4_config()["model_type"]
_PREFIX = "module.module."
_FULL = _CONFIG["layer_types"].index("full_attention")
_LINEAR = _CONFIG["layer_types"].index("linear_attention")


def _args() -> TrainerConfig:
    backend = SimpleNamespace(
        kv_channels=_CONFIG["head_dim"],
        hidden_size=_CONFIG["hidden_size"],
        num_attention_heads=_CONFIG["num_attention_heads"],
        num_query_groups=_CONFIG["num_key_value_heads"],
    )
    return TrainerConfig.model_construct(backend=backend, hf_checkpoint="unused")


def _param(name: str) -> torch.Tensor:
    """Shapes only matter to the split of the fused projections, so everything lives on meta."""
    hidden = _CONFIG["hidden_size"]
    heads, groups, head_dim = _CONFIG["num_attention_heads"], _CONFIG["num_key_value_heads"], _CONFIG["head_dim"]
    if name.endswith("linear_qkv.weight"):
        return torch.empty(groups * (2 * heads // groups + 2) * head_dim, hidden, device="meta")
    if name.endswith("shared_experts.linear_fc1.weight"):
        return torch.empty(2 * _CONFIG["shared_expert_intermediate_size"], hidden, device="meta")
    return torch.empty(4, hidden, device="meta")


def _converted_layer(layer: int) -> list[str]:
    converted = []
    for name in megatron_layer_names(_CONFIG, layer):
        # one expert of the grouped GEMM is the whole fused HF tensor
        mcore = name.replace(".weight0", "") if "mlp.experts." in name else name
        converted += [hf for hf, _ in convert_qwen3_8_next_to_hf(_args(), _PREFIX + mcore, _param(name))]
    return converted


def _fixture_layer(layer: int) -> list[str]:
    prefix = f"model.language_model.layers.{layer}."
    return [n for n in load_qwen4_hf_names() if n.startswith(prefix) and ".ple.ple_embedding." not in n]


@pytest.mark.parametrize(
    "layer",
    [
        pytest.param(_FULL, id="full-attention"),
        pytest.param(_LINEAR, id="linear-attention"),
        pytest.param(ple_layer_index(_CONFIG), id="ple"),
    ],
)
def test_qwen4_converter_round_trips_names(layer: int):
    converted = _converted_layer(layer)

    assert sorted(converted) == sorted(_fixture_layer(layer))


def test_qwen4_ple_layer_is_a_linear_attention_layer_with_ple_weights():
    layer = ple_layer_index(_CONFIG)

    assert _CONFIG["layer_types"][layer] == "linear_attention"
    assert any(".ple.value_proj.weight" in n for n in _converted_layer(layer))


def test_qwen4_converter_round_trips_the_hc_mixer():
    names = [
        "module.module.decoder.hc_head_contraction.hc_norm_weight",
        "module.module.decoder.hc_head_contraction.input_mix_weight_down",
        "module.module.decoder.hc_head_contraction.input_mix_weight_up",
    ]
    converted = [hf for n in names for hf, _ in convert_qwen3_8_next_to_hf(_args(), n, torch.empty(1, device="meta"))]

    assert sorted(converted) == sorted(n for n in load_qwen4_hf_names() if ".hyper_connection_mixer." in n)


def test_qwen4_hf_config_class_name_reaches_the_qwen3_8_next_converter():
    """The converter is picked from the lowercased HF config class name, Qwen4MoeConfig."""
    from transformers import AutoConfig

    model_name = converter_model_name(
        SimpleNamespace(model_name=None), AutoConfig.for_model(**{"model_type": _MODEL_TYPE})
    )
    name = _PREFIX + "decoder.layers.3.self_attention_hyper_connection.hc_norm_weight"

    assert convert_to_hf_names(_args(), model_name, name, torch.empty(1, device="meta")) == [
        "model.language_model.layers.3.attn_hyper_connection.hc_norm.weight"
    ]
