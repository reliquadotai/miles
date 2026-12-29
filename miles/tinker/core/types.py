"""Shared commands, datums, and configuration for the Tinker gateway.

An internal datum has tokens = model_input + target_tokens[-1:] and explicit target_tokens.
Its target_len counts every label position, including prompt positions; loss inputs align to it.
"""

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol


class CommandOp(str, Enum):
    FORWARD_BACKWARD = "forward_backward"
    FORWARD_ONLY = "forward_only"
    OPTIM_STEP = "optim_step"
    SAVE_STATE = "save_state"
    LOAD_STATE = "load_state"
    SAVE_WEIGHTS_FOR_SAMPLER = "save_weights_for_sampler"
    SAVE_WEIGHTS_EXTERNAL = "save_weights_external"
    # the gateway's own automatic or final save (payload ``kind``); never accepted from a client
    GATEWAY_SAVE = "gateway_save"

    def is_batch(self) -> bool:
        """Batch ops pack into BatchUnits; every other op is a barrier."""
        return self in (CommandOp.FORWARD_BACKWARD, CommandOp.FORWARD_ONLY)

    def requires_model_close_on_failure(self, category: str) -> bool:
        if self == CommandOp.LOAD_STATE:
            # a load is refused as a user error before the slot changes
            return category != "user"
        return self in (CommandOp.FORWARD_BACKWARD, CommandOp.OPTIM_STEP)


# wire loss_fn_inputs key -> internal datum key
LOSS_INPUT_KEYS = {
    "weights": "weights",
    "advantages": "advantages",
    "logprobs": "sampling_logprobs",
    "draw_keys": "draw_keys",
    "draw_mask": "draw_mask",
    "sequence_ratio_mask": "sequence_ratio_mask",
    # reliquary_gate: the rollout's group, one value repeated over the datum (the gateway judges groups itself)
    "group_ids": "group_ids",
}
# loss inputs kept as int64 (a Gumbel key is a full 64-bit integer; float would lose its bits)
INTEGER_LOSS_INPUTS = ("draw_keys", "group_ids")

# the losses verified in the forward when they train miner samples (Tinker mode, ``verify_samples``): the RL losses
# substitute v*; cross_entropy (SFT, and the backward pass of the SDK's forward_backward_custom, whose weights are the
# client's gradient on the miner's tokens) only drops rejected rows
SUBSTITUTED_LOSS_FNS = ("importance_sampling", "ppo", "cispo", "dro", "gspo")
VERIFIED_LOSS_FNS = (*SUBSTITUTED_LOSS_FNS, "cross_entropy")

# the loss input every term of the loss is multiplied by: a datum where it is zero everywhere has a zero gradient.
# Absent: dro (its divergence term does not depend on the advantage) and the losses the gateway judges by group
GRADIENT_SCALE_KEYS = {
    "cross_entropy": "weights",
    "importance_sampling": "advantages",
    "ppo": "advantages",
    "cispo": "advantages",
    "gspo": "advantages",
}

# reject missing loss inputs before they enter a shared batch
LOSS_FN_INPUTS = {
    "cross_entropy": ("weights",),
    "importance_sampling": ("logprobs", "advantages"),
    "ppo": ("logprobs", "advantages"),
    "cispo": ("logprobs", "advantages"),
    "dro": ("logprobs", "advantages"),
    "gspo": ("logprobs", "advantages", "sequence_ratio_mask"),
    "gumbel_match": ("logprobs", "advantages", "draw_keys"),
    "reliquary_gate": ("logprobs", "advantages", "draw_keys", "draw_mask", "group_ids"),
}


class UserInputError(Exception):
    """Rejected request content; fails the future with category user."""


class NotFoundError(Exception):
    """A checkpoint, or a download URL's target, that does not exist (any more)."""


class OwnershipError(Exception):
    """model/checkpoint does not belong to the caller's tenant."""


class MirrorError(Exception):
    """The market's bucket did not take a mirror call; ``code`` is the market's refusal (scope, size, closed, ...)."""

    def __init__(self, message: str, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


class CheckpointMirror(Protocol):
    """Where named saves are mirrored (the market's bucket); raises MirrorError."""

    async def upload(self, model_id: str, kind: str, name: str, commit_id: str, root_dir: str, files: list[str], *,
                     ttl_seconds: int | None, created_at: float) -> dict: ...

    # presigned GET URLs by local file name
    async def checkpoint_urls(self, model_id: str, kind: str, name: str, commit_id: str,
                              files: list[str]) -> dict[str, str]: ...

    async def delete(self, model_id: str, kind: str, name: str) -> None: ...


@dataclass
class GatewayConfig:
    base_model: str
    n_slots: int
    checkpoint_root: str
    vocab_size: int
    # the model family's official Tinker names were checked; save_weights_external is refused otherwise
    exports_tinker_names: bool
    max_datums_per_request: int = 1024
    max_tokens_per_datum: int = 32768
    max_tokens_per_sample: int = 32768
    max_tokens_per_request: int = 4_000_000
    max_samples_per_request: int = 64
    max_lora_rank: int = 32  # the slot capacity the server was built with (--lora-rank)
    lora_alpha: float | None = None  # None: 2 * rank
    lora_type: str = "lora"
    experts_shared_outer_loras: bool = False
    # the base's architecture fingerprint, recorded in the adapters this gateway commits
    base_model_fingerprint: str | None = None
    # what the server-wide adapter layout trains; create_model rejects deviations
    trains_attn: bool = True
    trains_mlp: bool = True
    trains_unembed: bool = False
    # download URLs are built from it; None: from the URL each request arrived at, wrong behind an ingress
    public_url: str | None = None
    lease_timeout_s: float = 300.0  # sessions stale beyond this lose their sampling, models, and slots
    batch_token_budget: int = 262_144  # packing bound per BatchUnit

    # a forward_backward datum whose gradient is zero (GRADIENT_SCALE_KEYS) runs the forward alone: same outputs,
    # verdicts and routing statistics, no backward
    skip_zero_gradient_backward: bool = False

    full_training: bool = False
    # Tinker mode: samples are registered at sample time and verified when they come back in a built-in loss
    verify_samples: bool = False
    sample_ttl_s: float = 3600.0
    max_samples_per_tenant: int = 200_000
    # a sample whose largest Gumbel gap is over this trains (substituted) but its miner is not paid (RL_SUBSTITUTE_GAP)
    pay_gap: float = 3.0

    def __post_init__(self) -> None:
        if self.full_training and self.n_slots != 1:
            raise ValueError("full training supports one active model per trainer")
        if self.full_training and self.skip_zero_gradient_backward:
            raise ValueError("full training counts every forward_backward of a step; it cannot skip a backward")


@dataclass
class Command:
    model_id: str
    seq_id: int
    op: CommandOp
    payload: dict
    request_id: str
    arrival: int  # global submit order for selecting the scheduler's seed
    validation_error: str | None = None


@dataclass
class ModelRecord:
    model_id: str
    session_id: str
    tenant: str
    slot: int
    base_model: str
    lora_rank: int | None
    lora_alpha: float | None
    create_request_id: str
    request_id_by_seq: dict[int, str] = field(default_factory=dict)
    slot_initialized: bool = False
    # failed publications burn their version number, leaving gaps
    next_sampler_version: int = 1
    # automatic and final saves: optimizer steps taken, and what the latest named save holds
    optimizer_steps: int = 0
    weights_version: int = 0  # bumped by every optimizer step and load
    saved_step: int = 0
    saved_version: int | None = None
    last_save_at: float = field(default_factory=time.monotonic)
    # a failed automatic save waits a full period too (no retry storm while the market is down)
    last_auto_attempt_at: float = float("-inf")  # never attempted, whatever the clock origin
    auto_saves: list[int] = field(default_factory=list)  # steps of the kept automatic saves, oldest first


@dataclass
class SessionRecord:
    tenant: str
    last_heartbeat: float
    models_by_seq: dict[int, tuple[str, str]] = field(default_factory=dict)
    sampling_sessions_by_seq: dict[int, str] = field(default_factory=dict)


@dataclass
class SamplingSessionRecord:
    tenant: str
    model_path: str | None
    session_id: str
    samples_by_seq: dict[int, tuple[str, list[str]]] = field(default_factory=dict)
