import asyncio
import logging
from contextlib import suppress

import uvicorn

from miles.backends.training_utils.checkpoint.adapter.parametrization import base_model_fingerprint
from miles.ray.placement_group import create_trainer_handles
from miles.ray.rollout.router_manager import resolve_router_addrs
from miles.ray.specs.inference import compute_router_providers, create_inference_controller_handle
from miles.ray.specs.train import ACTOR_ROLE, compute_trainer_configs
from miles.ray.train.init_request import TrainerControllerInitRequest
from miles.tinker.arguments import configure_tinker_args, validate_tinker_args
from miles.tinker.core.service import TinkerService
from miles.tinker.core.types import GatewayConfig
from miles.tinker.full_training import FullTrainingBackend
from miles.tinker.market_sampler import MarketBackend, market_forwarders, market_settings, mount_adapter_route
from miles.tinker.mirror import CheckpointMirror, task_id_from_market_url
from miles.tinker.restore import CheckpointRestorer
from miles.tinker.routing import DatumRouting, parse_routing_shape
from miles.tinker.runtime import MilesBackend, take_checkpoint_root
from miles.tinker.server.app import build_app, internal_token
from miles.tinker.server.encoding import assert_installed_sdk_version
from miles.tinker.server.vision import VisionPreprocessor
from miles.utils.args.trainer_utils import compute_trainer_ckpt_load_config
from miles.utils.arguments import parse_args
from miles.utils.async_utils import Disposer, with_disposer
from miles.utils.hf_utils.config import load_hf_config
from miles.utils.http_utils import init_http_client
from miles.utils.lora.hf_lora_targets import get_hf_lora_targets
from miles.utils.orchestration_utils import ArgvOrchestratorStartupInfo, init_orchestration_script

logger = logging.getLogger(__name__)


def _may_train_router_loss(args) -> bool:
    """An MoE auxiliary loss has a gradient whatever the datum's advantages; an unset coefficient may come from the
    checkpoint's config (``router_aux_loss_coef``)."""
    base_args = args.raw_megatron.base_args
    if not base_args.get("num_experts"):
        return False
    coefficient = base_args.get("moe_aux_loss_coeff")
    coefficients = coefficient if isinstance(coefficient, list) else [coefficient]
    return any(value != 0 for value in coefficients) or bool(base_args.get("moe_z_loss_coeff"))


async def serve(args, *, disposer: Disposer):
    assert_installed_sdk_version()
    assert args.tinker_full_training or args.multi_lora, "select --tinker-full-training or --multi-lora-n-adapters"
    validate_tinker_args(args)
    trainer_configs = compute_trainer_configs(args)
    [actor_config] = [config for config in trainer_configs if config.role == ACTOR_ROLE]
    ckpt_load_config = compute_trainer_ckpt_load_config(args, actor_config)
    assert ckpt_load_config is not None
    assert ckpt_load_config.load == args.hf_checkpoint, "Tinker trainers and engines must start from the same HF checkpoint"
    full_hf_config = load_hf_config(args.hf_checkpoint)
    hf_config = full_hf_config.get_text_config()
    max_tokens_per_datum = hf_config.max_position_embeddings
    if args.max_tokens_per_gpu is not None:
        # The trainer pads each packed microbatch to this multiple.
        pad_size = args.raw_megatron.base_args["tensor_model_parallel_size"] * args.data_pad_size_multiplier
        local_token_limit = args.max_tokens_per_gpu // pad_size * pad_size
        if args.raw_megatron.base_args["context_parallel_size"] > 1:
            # each rank holds two equal zigzag chunks per datum
            local_token_limit -= local_token_limit % 2
        trainer_token_limit = local_token_limit * args.raw_megatron.base_args["context_parallel_size"]
        max_tokens_per_datum = min(max_tokens_per_datum, trainer_token_limit)
    assert max_tokens_per_datum > 0, "trainer token budget must fit at least one padding block"
    engine_context_length = args.sglang.common_value("context_length") or hf_config.max_position_embeddings
    # SGLang rejects inputs with len >= min(context_len - 1, kv_capacity - 1) - 5, assuming the KV pool
    # exceeds one context; a sequence sampled up to the window must still be accepted as a scoring prompt.
    max_tokens_per_sample = min(max_tokens_per_datum, engine_context_length - 7)
    # a second gateway on this root fails here, not after the trainer and engines start; released after they stop
    checkpoint_root_lock = take_checkpoint_root(args.tinker_checkpoint_root)
    disposer.add(checkpoint_root_lock.close)
    capability = init_orchestration_script(ArgvOrchestratorStartupInfo.create(args), disposer=disposer)
    trainer_request = TrainerControllerInitRequest(
        num_rollout=args.num_rollout,
        wandb_run_id=args.wandb_run_id,
        mlflow_run_id=args.mlflow_run_id,
        ckpt_load_config=ckpt_load_config,
    )

    # --debug-train-only: no SGLang (the miners sample from exported weights); the controller's init is a no-op
    if args.starts_inference_engines:
        await resolve_router_addrs(args, router_providers=compute_router_providers(args, capability=capability))
    inference_controller = create_inference_controller_handle(capability=capability)
    await inference_controller.init()
    disposer.add(inference_controller)
    args.inference_runtime_mut_state.set_(await inference_controller.get_inference_runtime_immut_state())
    init_http_client(args)

    trainer = create_trainer_handles(args, trainer_configs=trainer_configs, capability=capability)[
        actor_config.trainer_id
    ]
    await trainer.init(trainer_request)
    disposer.add(trainer)

    # --tinker-vision: the checkpoint's image processor turns image chunks into the mm provider's inputs
    vision = VisionPreprocessor.from_checkpoint(args.hf_checkpoint) if args.tinker_vision else None
    vision_kwargs = {"vision": True, "merge_size": vision.merge_size} if vision is not None else {}
    lora_layout = get_hf_lora_targets(full_hf_config.to_dict())
    config = GatewayConfig(
        base_model=args.tinker_base_model or args.hf_checkpoint,
        n_slots=1 if args.tinker_full_training else args.multi_lora_n_adapters,
        full_training=args.tinker_full_training,
        skip_zero_gradient_backward=not (
            args.tinker_full_training or args.tinker_backward_zero_gradient or _may_train_router_loss(args)
        ),
        checkpoint_root=args.tinker_checkpoint_root,
        public_url=args.tinker_public_url,
        verify_samples=args.tinker_market_url is not None,
        vocab_size=hf_config.vocab_size,
        exports_tinker_names=bool(lora_layout.tinker_name_renames),
        max_tokens_per_datum=max_tokens_per_datum,
        max_tokens_per_sample=max_tokens_per_sample,
        lora_alpha=args.lora_alpha,
        lora_type=args.lora_type,
        experts_shared_outer_loras=args.experts_shared_outer_loras,
        base_model_fingerprint=base_model_fingerprint(hf_config.to_dict()),
        max_lora_rank=args.lora_rank,
        trains_attn=args.tinker_full_training or "attn" in args.tinker_lora_groups,
        trains_mlp=args.tinker_full_training or "mlp" in args.tinker_lora_groups,
        trains_unembed=args.tinker_full_training or "unembed" in args.tinker_lora_groups,
    )
    router_url = (
        f"http://{args.sglang_router_ip}:{args.sglang_router_port}" if args.starts_inference_engines else None
    )
    actor_world_size = args.actor_num_nodes * args.actor_num_gpus_per_node
    dp_size = actor_world_size // (
        args.raw_megatron.base_args["tensor_model_parallel_size"]
        * args.raw_megatron.base_args["pipeline_model_parallel_size"]
        * args.raw_megatron.base_args["context_parallel_size"]
    )
    if args.tinker_full_training:
        backend = FullTrainingBackend(
            trainer,
            router_url,
            dp_size=dp_size,
            inference_controller=inference_controller if args.starts_inference_engines else None,
            base_checkpoint=args.hf_checkpoint,
            **vision_kwargs,
        )
        await backend.pin_snapshot(None, None)
    else:
        backend = MilesBackend(trainer, router_url, lora_layout, dp_size=dp_size, **vision_kwargs)
    market = mirror = routing = None
    if args.tinker_routing is not None:
        assert args.tinker_market_url is not None, "--tinker-routing needs --tinker-market-url"
        routing = DatumRouting(parse_routing_shape(args.tinker_routing), args.tinker_routing_max_bytes)
    if args.tinker_market_url is not None:
        assert not args.tinker_full_training, "Tinker mode serves LoRA training"
        assert args.tinker_public_url, "Tinker mode needs --tinker-public-url: miners fetch adapters there"
        token, secret = market_settings()
        backend = market = MarketBackend(backend, market_url=args.tinker_market_url, token=token, secret=secret,
                                         public_url=args.tinker_public_url, routing=routing is not None)
        # named saves are acknowledged once in the order's bucket (the market grants the URLs)
        task_id = args.tinker_task_id or task_id_from_market_url(args.tinker_market_url)
        assert task_id, "Tinker mode needs --tinker-task-id (or a market URL ending in /rl/<task_id>/trainer)"
        mirror = CheckpointMirror(args.tinker_market_url, token, task_id=task_id)
    # a weights state a lost pod saved is fetched back from the order's bucket before a load
    restore = None if mirror is None else CheckpointRestorer(mirror, backend, config.checkpoint_root).restore
    service = TinkerService(backend, config, mirror=mirror, restore=restore, routing=routing)
    app = build_app(service, internal_token=internal_token(), vision=vision)
    if market is not None:
        mount_adapter_route(app, market)

    server = uvicorn.Server(
        uvicorn.Config(app, host=args.tinker_server_host, port=args.tinker_server_port, log_level="info")
    )
    logger.info(f"tinker gateway serving {config.base_model} on :{args.tinker_server_port}")
    # supervise both: a crashed dispatcher must take the HTTP server down with it,
    # not keep answering /healthz while every training future pends forever
    service_task = asyncio.create_task(service.run())
    server_task = asyncio.create_task(server.serve())
    if market is not None:
        for forwarder in market_forwarders(market, service):
            forward_task = asyncio.create_task(forwarder)
            forward_task.add_done_callback(lambda task: task.cancelled() or task.exception() and logger.error(
                "market forwarding stopped: %s", task.exception()))
    try:
        done, _ = await asyncio.wait({service_task, server_task}, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for task in (service_task, server_task):
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


if __name__ == "__main__":
    args = parse_args(entry="serve", preprocess_args=configure_tinker_args)
    asyncio.run(with_disposer(serve, args))
