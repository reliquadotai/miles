"""Multi-LoRA slot operations extending the shared Megatron model execution."""

import logging
from argparse import Namespace
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext

from megatron.core.distributed import DistributedDataParallel as DDP

from miles.backends.megatron_utils.lora.bridge_adapter_slots import BridgeAdapterSlots
from miles.backends.megatron_utils.lora.optimizer import SlotOptimizer, accumulate_gradients, step_slot_optimizers
from miles.backends.megatron_utils.model import run_forward_backward_pass, setup_train_iteration_config
from miles.backends.training_utils.data.rollout import get_data_iterator
from miles.backends.training_utils.metrics.log_utils import aggregate_train_losses
from miles.backends.training_utils.parallel import get_parallel_state
from miles.backends.training_utils.replay.data import fill_rollout_replay_data, uses_rollout_replay
from miles.utils.dumper_utils import DumperMegatronUtil, DumperPhase
from miles.utils.replay_base import all_replay_managers, routing_replay_manager
from miles.utils.types import RolloutBatch

logger = logging.getLogger(__name__)


@contextmanager
def _rollout_replay(args, model, data_iterator, num_microbatches, rollout_data, forward_only: bool) -> Iterator[None]:
    """Fill the rollout replays and hold the stage the full actor uses outside the train forward."""
    if not any(uses_rollout_replay(args, m) for m in all_replay_managers):
        yield
        return
    old_stages = [m.stage for m in all_replay_managers]
    try:
        fill_rollout_replay_data(
            args=args,
            models=model,
            data_iterator=data_iterator,
            num_microbatches=num_microbatches,
            rollout_data=rollout_data,
        )
        for m in all_replay_managers:
            m.stage = "replay_forward" if forward_only else "replay_backward"
        yield
    finally:
        for m, old_stage in zip(all_replay_managers, old_stages, strict=True):
            m.stage = old_stage
            m.stats_buffer = None
            if m.enabled:
                m.clear_all()


def routing_over_rows(stats, total_lengths: Sequence[int], qkv_format: str) -> list:
    """Per datum, ``stats`` at its rows (``total_length - 1``; row r is input token r). ``stats`` covers the
    microbatch: thd packs the datums in order; bshd is ``[S, B]``."""
    stats = stats.detach().to("cpu")
    if qkv_format == "bshd":
        by_position = stats.view(-1, len(total_lengths))
        return [by_position[: n - 1, b].clone() for b, n in enumerate(total_lengths)]
    assert stats.numel() >= sum(total_lengths), "routing stats shorter than the microbatch"
    out, offset = [], 0
    for n in total_lengths:
        out.append(stats[offset : offset + n - 1].clone())
        offset += n
    return out


def _routing_over_collector(args, forward_only: bool):
    """``(after_forward, by_index)``: after each microbatch's train forward, the routing statistic the market's group
    rule reads, per datum (by sample index); ``(None, None)`` when it is not computed."""
    m = routing_replay_manager
    if forward_only or m.stats_epsilon is None or not uses_rollout_replay(args, m):
        return None, None
    by_index: dict[int, object] = {}
    warned = []

    def after_forward(batch: dict) -> None:
        if m.stats_buffer is None:
            if not warned:
                warned.append(True)
                # once per work unit
                logger.warning("a replayed forward left no routing stats buffer; its samples get no routing stats "
                               "(first such microbatch: samples %s)", list(batch["sample_indices"]))
            return
        rows = routing_over_rows(m.stats_buffer, list(batch["total_lengths"]), args.qkv_format)
        m.stats_buffer = None  # each microbatch reads its own forward's buffer
        by_index.update({int(i): row for i, row in zip(batch["sample_indices"], rows, strict=True)})

    return after_forward, by_index


def run_forward_backward(
    args: Namespace,
    batch_id: int,
    model: Sequence[DDP],
    adapter_slots: BridgeAdapterSlots,
    rollout_data: RolloutBatch,
    *,
    forward_only: bool = False,
    defer_grad_sync: bool = False,
) -> dict:
    """``defer_grad_sync``: the backward only adds into the DDP buffer (no reduction, no snapshot of earlier
    commands); the caller reduces once before its optimizer step (full training, which cannot afford a copy)."""
    data_iterator, num_microbatches = get_data_iterator(args, model, rollout_data)
    assert len(num_microbatches) == 1, "a work unit is a single forward/backward pass"

    for iterator in data_iterator:
        iterator.reset()
    for model_chunk in model:
        model_chunk.train()
    # disable_optimizer: bf16 loss scaling is the identity, so the pass needs no optimizer
    config = setup_train_iteration_config(args, model, None, disable_optimizer=True)
    if defer_grad_sync:
        assert not args.backend.overlap_grad_reduce, "deferred grad sync reduces once, in the optimizer step"
        config.finalize_model_grads_func = None

    dumper_phase_util = DumperMegatronUtil(args, model, DumperPhase.FWD_BWD, rollout_id=batch_id)
    after_forward, routing_over = _routing_over_collector(args, forward_only)
    with (
        _rollout_replay(args, model, data_iterator, num_microbatches, rollout_data, forward_only),
        nullcontext() if forward_only or defer_grad_sync else accumulate_gradients(model),
    ):
        losses_reduced = run_forward_backward_pass(
            args,
            dumper_phase_util,
            data_iterator,
            model,
            num_microbatches[0],
            num_rollouts=None,
            forward_only=forward_only,
            adapter_slots=adapter_slots,
            after_forward=after_forward,
        )
    per_datum_outputs = [output for microbatch in losses_reduced for output in microbatch["per_datum"]]
    if routing_over:
        for output in per_datum_outputs:
            if (row := routing_over.get(int(output["sample_index"]))) is not None:
                output["routing_over"] = row
    dumper_phase_util.finalize(model)

    if get_parallel_state().is_pp_last_stage:
        return {"metrics": aggregate_train_losses(losses_reduced, None), "per_datum": per_datum_outputs}
    return {"metrics": {}, "per_datum": per_datum_outputs}


def optim_step(
    slot_optimizers: dict[int, SlotOptimizer],
    adam_params_by_slot: dict[int, dict],
) -> dict[int, dict]:
    stepped = {slot: slot_optimizers[slot] for slot in adam_params_by_slot}
    return step_slot_optimizers(stepped, adam_params_by_slot)


def load_slot(
    args: Namespace, model: Sequence[DDP], adapter_slots: BridgeAdapterSlots, slot: int, rank: int, alpha: float
) -> SlotOptimizer:
    # the gateway takes no per-adapter seed
    adapter_slots.init(slot, rank, alpha, seed=None)
    slot_optimizer = SlotOptimizer(args, model, slot, adapter_slots.slot_parameters(slot))
    slot_optimizer.zero_grads()
    return slot_optimizer


def unload_slot(adapter_slots: BridgeAdapterSlots, slot_optimizer: SlotOptimizer) -> None:
    """The caller drops the instance afterwards; its state dies with it."""
    adapter_slots.clear(slot_optimizer.slot)
    slot_optimizer.zero_grads()
