from miles.tinker.routing import parse_routing_shape
from miles.utils.lora.hf_lora_targets import LORA_TARGET_GROUPS, parse_lora_targets


def configure_tinker_routing(args):
    routing = getattr(args, "tinker_routing", None)
    epsilon = getattr(args, "tinker_routing_stats_epsilon", None)
    if routing is None:
        assert epsilon is None, "--tinker-routing-stats-epsilon needs --tinker-routing"
        return
    shape = parse_routing_shape(routing)
    assert getattr(args, "tinker_routing_max_bytes", 1) > 0, "--tinker-routing-max-bytes must be positive"
    hf_checkpoint = getattr(args, "hf_checkpoint", None)
    if hf_checkpoint is not None:
        _check_routing_shape(shape, hf_checkpoint)
    args.use_rollout_routing_replay = True
    args.rollout_routing_stats_epsilon = epsilon


def _check_routing_shape(shape, hf_checkpoint: str) -> None:
    """``--tinker-routing L,K,E`` must be the model's layers, experts per token and experts."""
    from miles.utils.hf_utils.config import load_hf_config

    text = load_hf_config(hf_checkpoint).get_text_config()
    for field, given in (("num_hidden_layers", shape.layers), ("num_experts_per_tok", shape.top_k),
                         ("num_experts", shape.experts)):
        expected = getattr(text, field, None)
        if expected != given:
            raise ValueError(f"--tinker-routing {shape.layers},{shape.top_k},{shape.experts}: {field} is {given}, "
                             f"the model's {hf_checkpoint} config has {expected}")


def configure_tinker_args(args):
    assert args.train_backend == "megatron", "Tinker requires the Megatron backend"
    assert args.exclude_modules is None, "Tinker selects complete training groups; --exclude-modules is not supported"
    configure_tinker_routing(args)
    if getattr(args, "tinker_full_training", False):
        # trainer flags live on args or, after the args refactor, on args.backend
        def flag(name):
            backend = getattr(args, "backend", None)
            if hasattr(args, name):
                return getattr(args, name)
            return getattr(backend, name, None) if backend is not None else None

        assert (
            not args.multi_lora_n_adapters and not args.lora_rank and args.lora_adapter_path is None
        ), "full training cannot enable LoRA"
        assert flag("bf16") and not flag("fp16"), "Tinker full training currently requires BF16"
        assert flag("loss_scale") in (None, 1.0), "Tinker full training requires unit loss scaling"
        assert flag("optimizer") == "adam", "Tinker optim_step supplies Adam parameters"
        # the fused path marks grad_added_to_main_grad, and gradients now accumulate across commands without a
        # buffer zeroing: a later fp32-head (gumbel_match/reliquary_gate) command would lose its output-layer grad
        assert not flag("gradient_accumulation_fusion"), "Tinker full training requires --no-gradient-accumulation-fusion"
        assert not flag("calculate_per_token_loss"), "Tinker loss inputs already contain client normalization"
        assert (
            flag("use_dynamic_batch_size") or flag("micro_batch_size") == 1
        ), "full training requires --use-dynamic-batch-size or --micro-batch-size 1 for arbitrary SDK batches"
        assert flag("context_parallel_size") in (None, 1), "Tinker full training does not yet support context parallelism"
        assert not flag("offload_train") and not flag("colocate"), "Tinker requires resident trainer and inference GPUs"
        assert not flag("overlap_param_gather"), "Tinker full training does not yet support overlapping parameter gathers"
        assert not flag("use_precision_aware_optimizer"), "Tinker full training requires ordinary BF16 Adam"
        for name in (
            "indep_dp",
            "debug_disable_optimizer",
            "debug_rollout_only",
            "enable_mtp_training",
            "optimizer_cpu_offload",
            "stream_optimizer_state_to_disk",
            "rematerialize_param_from_master_weight",
        ):
            assert not flag(name), f"--{name.replace('_', '-')} is not supported with Tinker full training"
        args.tinker_lora_groups = []
        # as for LoRA: commands ship one work unit at a time, split over DP by the trainer
        args.use_dynamic_global_batch_size = True
        args.delay_split_train_data_by_dp = True
        return
    groups = parse_lora_targets(args.target_modules)
    if groups is None:
        groups = list(LORA_TARGET_GROUPS)
    assert set(groups) <= set(LORA_TARGET_GROUPS), "Tinker --target-modules accepts only attn,mlp,unembed groups"
    args.tinker_lora_groups = groups
    args.target_modules = groups
    # commands ship one work unit at a time; its size is the batch size
    args.use_dynamic_global_batch_size = True
    args.delay_split_train_data_by_dp = True


def validate_tinker_args(args):
    """Checks on the final arguments; preprocessing runs before --custom-config-path is merged."""
    # --save-interval and the other save-loop flags already require --save in miles_validate_args
    for flag, value in (("--save", args.save), ("--save-hf", args.save_hf)):
        assert value is None, f"Tinker does not support {flag}; checkpoints are saved through the Tinker API"
    assert args.tinker_checkpoint_root, "Tinker requires --tinker-checkpoint-root"
    if getattr(args, "tinker_vision", False):  # config-access-exempt: tinker args predate --tinker-vision
        _validate_vision_args(args)


MM_PROVIDER_NAMES = ("qwen3_5_mm_model_provider", "get_qwen3_8_next_mm_model_provider")


def _validate_vision_args(args):
    """Images train on a multimodal provider (Qwen3.5, Qwen4), with tower inputs and positions built by the
    gateway."""
    assert args.megatron_to_hf_mode == "raw", "--tinker-vision needs --megatron-to-hf-mode raw"
    provider = getattr(  # config-access-exempt: the provider path is a function config or a plain string
        args.custom_model_provider_path, "path", args.custom_model_provider_path
    )
    assert provider is not None and provider.endswith(
        MM_PROVIDER_NAMES
    ), f"--tinker-vision needs --custom-model-provider-path ending in one of {MM_PROVIDER_NAMES}, got {provider}"
    assert args.qkv_format == "thd", "--tinker-vision packs mRoPE positions per sample: use --qkv-format thd"
    assert (
        not args.multimodal_token_space_processing
    ), "--tinker-vision builds the image inputs itself: drop --multimodal-token-space-processing"
