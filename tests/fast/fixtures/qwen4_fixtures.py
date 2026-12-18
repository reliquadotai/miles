"""Qwen4-35B-A3B names and config: the released config.json and the HF parameter names, no weights."""

import json
from pathlib import Path

_DIR = Path(__file__).resolve().parent

# a pretokenized n-gram table and its buffers are read from the HF safetensors, never mapped
_UNMAPPED_HF_PREFIXES = ("mtp.", "model.visual.")


def load_qwen4_config() -> dict:
    return json.loads((_DIR / "qwen4_35b_a3b_config.json").read_text())


def load_qwen4_hf_names() -> list[str]:
    """Every HF parameter name the text model loads (mtp and vision excluded)."""
    names = [line.split()[0] for line in (_DIR / "qwen4_35b_a3b_weight_names.txt").read_text().splitlines() if line]
    return [n for n in names if not n.startswith(_UNMAPPED_HF_PREFIXES)]


def ple_layer_index(text_config: dict) -> int:
    """0-based decoder layer carrying PLE; the config's ids are sorted and 1-based."""
    return text_config["ple_layer_ids"][0] - 1


def megatron_layer_names(text_config: dict, layer: int) -> list[str]:
    """Megatron parameter names (without the module.module. prefix) of one decoder layer."""
    p = f"decoder.layers.{layer}."
    hc = ("hc_norm_weight", "input_mix_weight_down", "input_mix_weight_up", "block_inject_weight")
    names = [p + f"{slot}.{w}" for slot in ("self_attention_hyper_connection", "mlp_hyper_connection") for w in hc]
    names += [
        p + "mlp.router.weight",
        p + "mlp.shared_experts.linear_fc1.weight",
        p + "mlp.shared_experts.linear_fc2.weight",
        p + "mlp.shared_experts.gate_weight",
        p + "mlp.experts.linear_fc1.weight0",
        p + "mlp.experts.linear_fc2.weight0",
    ]
    if text_config["layer_types"][layer] == "full_attention":
        names += [
            p + "self_attention." + s
            for s in (
                "linear_qkv.weight",
                "linear_proj.weight",
                "q_layernorm.weight",
                "k_layernorm.weight",
                "indexer.index_qk_proj.weight",
                "indexer.q_layernorm",
                "indexer.k_layernorm",
            )
        ]
    else:
        names += [
            p + "self_attention.linear_attn." + s
            for s in (
                "in_proj_qkv.weight",
                "in_proj_z.weight",
                "in_proj_a.weight",
                "in_proj_b.weight",
                "conv1d.weight",
                "A_log",
                "dt_bias",
                "norm.weight",
                "out_proj.weight",
            )
        ]
    if layer == ple_layer_index(text_config):
        names += [
            p + "self_attention_hyper_connection.ple." + s
            for s in ("key_proj.weight", "value_proj.weight", "conv1d_weight", "norm_conv", "norm_key", "norm_query")
        ]
    return names


def megatron_global_names() -> list[str]:
    head = "decoder.hc_head_contraction."
    return [
        "embedding.word_embeddings.weight",
        "output_layer.weight",
        head + "hc_norm_weight",
        head + "input_mix_weight_down",
        head + "input_mix_weight_up",
    ]
