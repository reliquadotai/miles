"""Custom provider: miles' default model + forward hooks publishing the PLE
n-gram side channel (input token ids never reach a transformer layer).
"""

import logging
from typing import TYPE_CHECKING

from megatron.core.models.gpt import GPTModel

from miles_plugins.models.qwen3_8_next.ops.ple import (
    Qwen38NextFrozenNGramEmbedding,
    build_ngram_contexts_packed,
    clear_ple_batch,
    publish_ple_batch,
)

if TYPE_CHECKING:
    from miles.utils.args.runtime import TrainerConfig

logger = logging.getLogger(__name__)


def _find_ple_embedding(model):
    for _, module in model.named_modules():
        if isinstance(module, Qwen38NextFrozenNGramEmbedding):
            return module
    return None


def _install_ple_context_hooks(model: GPTModel) -> None:
    ple_embedding = _find_ple_embedding(model)
    if ple_embedding is None:
        return

    def pre_hook(_module, args, kwargs):
        input_ids = kwargs.get("input_ids")
        if input_ids is None and args:
            input_ids = args[0]
        if input_ids is None:
            return
        packed = kwargs.get("packed_seq_params")
        cu_seqlens = (
            getattr(packed, "cu_seqlens_q", None) if packed is not None else None
        )  # config-access-exempt: packed-sequence implementations may omit cumulative lengths
        flat = input_ids.reshape(-1)
        contexts = build_ngram_contexts_packed(flat, cu_seqlens, ple_embedding.ngram_size, ple_embedding.eos_token_id)
        ngram_ids = ple_embedding.compute_ngram_ids(contexts)
        publish_ple_batch(ngram_ids, cu_seqlens)

    def post_hook(_module, _args, _output):
        clear_ple_batch()

    model.register_forward_pre_hook(pre_hook, with_kwargs=True)
    model.register_forward_hook(post_hook)
    logger.info("PLE n-gram context hooks installed on the stage hosting the PLE layer")


def get_qwen3_8_next_model_provider(
    pre_process: bool = True, post_process: bool = True, vp_stage=None, *, args: "TrainerConfig"
):
    from miles.backends.megatron_utils.model_provider import get_model_provider_func

    base_provider = get_model_provider_func(
        type(args).model_validate(dict(args) | {"custom_model_provider_path": None})
    )

    model = base_provider(pre_process=pre_process, post_process=post_process, vp_stage=vp_stage)
    _install_ple_context_hooks(model)
    return model


def get_qwen3_8_next_mm_model_provider(
    pre_process: bool = True, post_process: bool = True, vp_stage=None, *, args: "TrainerConfig"
):
    """Qwen4 with images: this family's spec and PLE hooks, mRoPE from the HF config's sections, and the frozen
    vision tower (Qwen4's tower is Qwen3.5's, ``qwen3_5.vision``) merging its rows into the embedding.

    Launch with ``--custom-model-provider-path
    miles_plugins.models.qwen3_8_next.model_provider.get_qwen3_8_next_mm_model_provider`` and ``--tinker-vision``.
    The PLE n-gram ids hash the image pad ids, as the HF model and the miners' engines do. Text samples get
    positions equal on the three axes, which is plain RoPE.
    """
    from megatron.training.arguments import core_transformer_config_from_args

    from miles.utils.hf_utils.config import load_hf_config
    from miles_plugins.models.qwen3_5.mm_towers import check_multimodal_args, check_multimodal_setup, wire_mm_towers
    from miles_plugins.models.qwen3_5.model import _get_text_config
    from miles_plugins.models.qwen3_8_next.qwen3_8_next import get_qwen3_8_next_spec

    check_multimodal_args(args)
    backend = args.backend
    if backend.mtp_num_layers:
        raise ValueError("the Qwen4 multimodal model is built without MTP layers")
    if backend.overlap_moe_expert_parallel_comm:
        raise ValueError("the Qwen4 multimodal model merges media in forward, which the 1F1B schedule plan skips")
    if backend.fp8_param_gather:
        raise ValueError("the Qwen4 multimodal model does not support --fp8-param-gather")
    if getattr(backend, "context_parallel_size", 1) > 1:  # config-access-exempt: older backends omit CP
        # the QSA indexer reads each token's mRoPE row by its index in the whole packed sequence
        raise ValueError("the Qwen4 multimodal model runs without context parallelism")

    config = core_transformer_config_from_args(backend)
    rope_parameters = _get_text_config(load_hf_config(args.hf_checkpoint)).rope_parameters
    config.mrope_section = list(rope_parameters["mrope_section"])
    config.mrope_interleaved = bool(rope_parameters.get("mrope_interleaved", False))
    check_multimodal_setup(config, args.sglang)
    model = GPTModel(
        config=config,
        transformer_layer_spec=get_qwen3_8_next_spec(args, config, vp_stage),
        vocab_size=backend.padded_vocab_size,
        max_sequence_length=backend.max_position_embeddings,
        pre_process=pre_process,
        post_process=post_process,
        fp16_lm_cross_entropy=backend.fp16_lm_cross_entropy,
        parallel_output=True,
        share_embeddings_and_output_weights=not backend.untie_embeddings_and_output_weights,
        position_embedding_type="mrope",
        rotary_percent=backend.rotary_percent,
        rotary_base=backend.rotary_base,
        rope_scaling=backend.use_rope_scaling,
        vp_stage=vp_stage,
    )
    _install_ple_context_hooks(model)
    wire_mm_towers(model, args.hf_checkpoint)
    return model
