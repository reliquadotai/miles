"""Per-model command ordering and batch runs separated by barriers."""

from collections import deque
from dataclasses import dataclass, field

from miles.tinker.core.types import GRADIENT_SCALE_KEYS, Command, CommandOp


@dataclass
class PendingRequest:
    """One submitted command and its completion accounting."""

    command: Command
    datums: list[dict] = field(default_factory=list)  # batch ops only
    issued: set[int] = field(default_factory=set)  # datum indices already handed to a BatchUnit
    outputs: list[dict | None] = field(default_factory=list)
    remaining: int = 0
    zero_gradient: list[bool] = field(default_factory=list)  # aligned with ``datums``

    @property
    def is_batch_op(self) -> bool:
        return self.command.op.is_batch()

    def record_output(self, local_index: int, output: dict) -> bool:
        """Store one datum's result; True once every datum has reported."""
        self.outputs[local_index] = output
        self.remaining -= 1
        return self.remaining == 0

    def pack_key(self) -> tuple:
        """Datums pack into one BatchUnit only within the same (op, loss_fn, config)."""
        config = self.command.payload.get("loss_fn_config") or {}
        return (self.command.op, self.command.payload["loss_fn"], tuple(sorted(config.items())))


def has_zero_gradient(command: Command, datum: dict) -> bool:
    """A forward_backward datum that cannot move a weight, e.g. of a rollout group with the same reward everywhere."""
    if command.op != CommandOp.FORWARD_BACKWARD:
        return False
    scale = datum.get(GRADIENT_SCALE_KEYS.get(command.payload["loss_fn"]))
    return scale is not None and not any(scale)  # NaN is truthy: it keeps its backward


class ModelRequestQueue:
    def __init__(self, model_id: str, tenant: str, slot: int) -> None:
        self.model_id = model_id
        self.tenant = tenant
        self.slot = slot
        # seq_ids are 1-based
        self.last_enqueued_seq_id = 0
        self.pending_by_seq: dict[int, Command] = {}
        self.queue: deque[PendingRequest] = deque()

    def submit(self, command: Command) -> None:
        """Accept one deduplicated command; feed the queue in seq order."""
        self.pending_by_seq[command.seq_id] = command
        self._enqueue_contiguous_commands()

    def _enqueue_contiguous_commands(self) -> None:
        while self.last_enqueued_seq_id + 1 in self.pending_by_seq:
            self.last_enqueued_seq_id += 1
            next_command = self.pending_by_seq.pop(self.last_enqueued_seq_id)
            pending = PendingRequest(command=next_command)
            if pending.is_batch_op and pending.command.validation_error is None:
                pending.datums = next_command.payload["datums"]
                pending.remaining = len(pending.datums)
                pending.outputs = [None] * len(pending.datums)
                pending.zero_gradient = [has_zero_gradient(next_command, datum) for datum in pending.datums]
            self.queue.append(pending)

    def append_gateway(self, command: Command) -> None:
        """The gateway's own barrier, behind every command already queued."""
        self.queue.append(PendingRequest(command=command))

    def open_batch_run(self) -> list[PendingRequest]:
        """The leading run of batch-op commands; their datums are all issuable."""
        run = []
        for pending in self.queue:
            if not pending.is_batch_op or pending.command.validation_error is not None:
                break
            run.append(pending)
        return run

    def ready_barrier(self) -> PendingRequest | None:
        """The head barrier, executable once every batch op ahead of it completed."""
        if self.queue and not self.queue[0].is_batch_op and self.queue[0].command.validation_error is None:
            return self.queue[0]
        return None

    def finish(self, pending: PendingRequest) -> None:
        self.queue.remove(pending)
