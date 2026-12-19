import importlib.util
import re
import sys
from pathlib import Path

from miles.utils.external_utils.model_args_utils import load_model_args
from tests.fast.backends.megatron_utils.test_qwen3_5_mtp_bridge_mapping import (
    _reset_stubs_after_test,  # noqa: F401
    load_bridge_module,
)
from tests.fast.fixtures.qwen4_fixtures import (
    load_qwen4_config,
    load_qwen4_hf_names,
    megatron_global_names,
    megatron_layer_names,
)

_ROOT = Path(__file__).resolve().parents[4]


def _flags(args: str) -> dict[str, str]:
    tokens = args.split()
    flags: dict[str, str] = {}
    for i, token in enumerate(tokens):
        if token.startswith("--"):
            nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
            flags[token] = "" if nxt.startswith("--") else nxt
    return flags


def test_qwen4_model_args_match_config():
    text = load_qwen4_config()["text_config"]
    flags = _flags(load_model_args("qwen4-35B-A3B"))

    assert flags["--num-layers"] == "40" == str(text["num_hidden_layers"])
    assert flags["--hidden-size"] == "2048" == str(text["hidden_size"])
    assert flags["--num-experts"] == "256" == str(text["num_experts"])
    assert flags["--moe-router-topk"] == "8" == str(text["num_experts_per_tok"])
    assert flags["--moe-ffn-hidden-size"] == str(text["moe_intermediate_size"])
    assert flags["--moe-shared-expert-intermediate-size"] == str(text["shared_expert_intermediate_size"])
    assert flags["--num-attention-heads"] == str(text["num_attention_heads"])
    assert flags["--num-query-groups"] == str(text["num_key_value_heads"])
    assert flags["--kv-channels"] == str(text["head_dim"])
    assert float(flags["--rotary-percent"]) == text["partial_rotary_factor"]
    assert flags["--rotary-base"] == str(text["rope_parameters"]["rope_theta"])
    assert flags["--vocab-size"] == "248320" == str(text["vocab_size"])
    assert "--mtp-num-layers" not in flags


def test_qwen4_model_args_install_the_ple_hooks():
    # The PLE layers read n-gram ids that only the custom provider's forward hooks publish (a gateway run without it
    # fails at the first forward).
    flags = _flags(load_model_args("qwen4-35B-A3B"))
    assert flags["--custom-model-provider-path"] == (
        "miles_plugins.models.qwen3_8_next.model_provider.get_qwen3_8_next_model_provider"
    )


def test_qwen4_model_args_follow_the_layer_count():
    assert _flags(load_model_args("qwen4-35B-A3B", nlayers=4))["--num-layers"] == "4"


_REGISTERED: dict[str, list[str]] = {}


def _load_qwen4_bridge():
    base = load_bridge_module()
    sys.modules["miles_plugins.mbridge.qwen3_5"] = base
    _REGISTERED.clear()

    def register_model(names):
        def decorator(cls):
            _REGISTERED[cls.__name__] = list(names)
            return cls

        return decorator

    sys.modules["mbridge.core"].register_model = register_model
    _complete_mbridge_stub(sys.modules["mbridge.models"].Qwen2MoEBridge)
    path = _ROOT / "miles_plugins" / "mbridge" / "qwen3_8_next.py"
    spec = importlib.util.spec_from_file_location("test_qwen4_bridge_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _complete_mbridge_stub(stub: type) -> None:
    """Only mbridge's own dispatch (LLMBridge) is reimplemented here, as at ISEEKYAN/mbridge 89eb1088, the pin in docker/.

    The mapping tables, the mlp lookup and the "other" fallback are the fork's code.
    """

    def mapping_attention(self, name: str) -> list[str]:
        layer_number = name.split(".")[2]
        for keyword, mapped in self._ATTENTION_MAPPING.items():
            if keyword in name:
                return [x.format(layer_number=layer_number) for x in mapped]
        raise NotImplementedError(f"Unsupported parameter name: {name}")

    def mapping_to_hf(self, name: str) -> list[str]:
        if name in self._DIRECT_MAPPING:
            return [self._DIRECT_MAPPING[name]]
        if ".self_attention." in name:
            return self._weight_name_mapping_attention(name)
        if "mlp" in name:
            return self._weight_name_mapping_mlp(name)
        return self._weight_name_mapping_other(name)

    stub._weight_name_mapping_attention = mapping_attention
    stub._weight_name_mapping_mcore_to_hf = mapping_to_hf


def test_qwen4_bridge_maps_every_non_mtp_weight():
    config = load_qwen4_config()["text_config"]
    module = _load_qwen4_bridge()
    bridge = module.Qwen38NextBridge.__new__(module.Qwen38NextBridge)

    owner: dict[str, str] = {}
    mcore_names = megatron_global_names()
    for layer in range(config["num_hidden_layers"]):
        mcore_names += megatron_layer_names(config, layer)
    for mcore in mcore_names:
        for hf in bridge._weight_name_mapping_mcore_to_hf(mcore):
            assert hf not in owner, f"{hf} is the image of both {owner[hf]} and {mcore}"
            owner[hf] = mcore

    # the final mixer's hc_norm is the final norm, so the head mixer maps without a final_layernorm
    fixture = set(load_qwen4_hf_names())
    # the n-gram table and its buffers are not parameters of the Megatron model
    fixture = {n for n in fixture if not re.search(r"\.ple\.ple_embedding\.", n)}
    assert set(owner) == fixture


def test_qwen4_is_registered_under_its_hf_model_type():
    module = _load_qwen4_bridge()

    names = _REGISTERED[module.Qwen38NextBridge.__name__]
    assert "qwen4_moe" in names
    assert "qwen4_exp" in names
