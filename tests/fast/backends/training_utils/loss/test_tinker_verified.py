"""Built-in Tinker losses on miner samples: verification in the same forward (``hub/verified.py``)."""

import json

import socket

import pytest
import torch
import torch.distributed as dist
from tests.fast.dist_utils import init_gloo

from miles.backends.training_utils.loss.hub import losses as loss_hub
from miles.backends.training_utils.loss.hub import reliquary_gate as rg
from miles.backends.training_utils.loss.hub import tinker_losses as tl
from miles.backends.training_utils.loss.hub.verified import VERIFIABLE_LOSSES
from miles.backends.training_utils.parallel import GroupInfo, ParallelState, set_parallel_state

from .loss_test_utils import make_args

VOCAB = 64
SHAPES = [(12, 8), (11, 8), (10, 6)]  # (total length, response length)


@pytest.fixture(scope="module")
def gloo():
    """One-process gloo world for the TP collectives, torn down so later tests see no process group."""
    owned = not dist.is_initialized()
    if owned:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        init_gloo(0, 1, port=port)
    yield
    if owned:
        dist.destroy_process_group()


@pytest.fixture
def args(tmp_path, gloo):
    (tmp_path / "config.json").write_text(json.dumps({"vocab_size": VOCAB}))
    trivial = GroupInfo(rank=0, size=1, group=None)
    tp = GroupInfo(rank=0, size=1, group=dist.new_group([0]))
    set_parallel_state(ParallelState(intra_dp=trivial, intra_dp_cp=trivial, cp=trivial, tp=tp, pp=trivial,
                                     ep=trivial, etp=trivial, indep_dp=trivial, is_pp_last_stage=True))
    return make_args(true_on_policy_mode=False, rollout_temperature=1.0, log_probs_chunk_size=64, allgather_cp=False,
                     multi_lora=True, calculate_per_token_loss=False, recompute_loss_function=False,
                     use_dynamic_global_batch_size=True, global_batch_size=len(SHAPES), hf_checkpoint=str(tmp_path))


def _batch(loss_fn: str, logits_rows: list[torch.Tensor]):
    g = torch.Generator().manual_seed(3)
    batch = {
        "loss_fn": loss_fn,
        "unconcat_tokens": [torch.randint(0, VOCAB, (t,), generator=g) for t, _ in SHAPES],
        "target_tokens": [torch.randint(0, VOCAB, (r,), generator=g).tolist() for _, r in SHAPES],
        "total_lengths": [t for t, _ in SHAPES],
        "response_lengths": [r for _, r in SHAPES],
        "advantages": [(torch.rand(r, generator=g) + 0.5).tolist() for _, r in SHAPES],
        "rollout_log_probs": [torch.rand(r, generator=g) * -2 - 1 for _, r in SHAPES],
        "loss_masks": [torch.ones(r) for _, r in SHAPES],
        "loss_weights": [[1.0] * r for _, r in SHAPES],
        "sample_indices": list(range(len(SHAPES))),
        "dynamic_global_batch_size": len(SHAPES),
        "draw_keys": [torch.randint(1, 2**62, (r,), generator=g).tolist() for _, r in SHAPES],
        # datum 2 is the customer's own tokens: nothing drawn
        "draw_mask": [[1.0] * 8, [1.0] * 8, [0.0] * 6],
    }
    return batch


def _logits(seed: int = 5) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    # peaked rows: the draw is mostly the argmax, so an honest miner's tokens pass every gap test
    return (torch.randn(sum(t for t, _ in SHAPES), VOCAB, generator=g) * 6).unsqueeze(0)


def _honest(args, batch, logits):
    """The tokens an honest miner draws for these keys: the gate's v*."""
    per, _ = rg.gate_batch(args, batch, logits, {})
    return [out["vstar"].tolist() for out in per]


def test_built_in_losses_are_wrapped():
    for name in VERIFIABLE_LOSSES:
        assert loss_hub.get_loss_function(None, name).__name__ == f"verified_{name}_loss_function"
    assert "cross_entropy" in VERIFIABLE_LOSSES
    assert loss_hub.get_loss_function(None, "reliquary_gate") is tl.TINKER_LOSS_FUNCTIONS["reliquary_gate"]


@pytest.mark.parametrize("loss_fn", VERIFIABLE_LOSSES)
def test_no_drawn_position_is_the_plain_loss(args, loss_fn):
    logits = _logits().requires_grad_(True)
    batch = _batch(loss_fn, [])
    batch["sequence_ratio_mask"] = [[1.0] * r for _, r in SHAPES]
    batch["draw_mask"] = [[0.0] * r for _, r in SHAPES]
    loss, log = loss_hub.get_loss_function(args, loss_fn)(args, batch, logits, None)
    plain, plain_log = tl.TINKER_LOSS_FUNCTIONS[loss_fn](args, batch, logits, None)
    torch.testing.assert_close(loss, plain)
    assert all("gate" not in out and "drawn" not in out for out in log["per_datum"])


def test_honest_substituted_and_own_datums(args):
    logits = _logits().requires_grad_(True)
    batch = _batch("importance_sampling", [])
    honest = _honest(args, batch, logits.detach())
    own = list(batch["target_tokens"][2])
    batch["target_tokens"] = [honest[0], list(honest[1]), own]
    batch["target_tokens"][1][3] = (honest[1][3] + 1) % VOCAB  # one token the draw did not give

    loss, log = loss_hub.get_loss_function(args, "importance_sampling")(args, batch, logits, None)
    loss.backward()
    gates = {int(o["sample_index"]): o["gate"].tolist() for o in log["per_datum"]}
    vstar = {int(o["sample_index"]): o["vstar"].tolist() for o in log["per_datum"]}
    # (admitted, n_stoch, m_stoch, n_drawn, m_drawn, max_gap, last_gap, n_substitute)
    assert gates[0][0] == 1.0 and gates[0][3:5] == [8.0, 8.0] and gates[0][5] == 0.0
    assert gates[1][3:5] == [8.0, 7.0] and gates[1][5] > 0.0
    assert vstar[1] == honest[1], "the substituted target is the trainer's pick"
    assert gates[2][0] == 1.0 and gates[2][3] == 0.0, "the customer's own datum is never refused"
    drawn = {int(o["sample_index"]): o["drawn"].tolist() for o in log["per_datum"]}
    assert drawn == {0: [1.0] * 8, 1: [1.0] * 8, 2: [0.0] * 6}, "the customer sees which positions it trained on"

    # expected: importance sampling on v* targets; the miners' rows take ratio 1 (the training logprobs, never the
    # sampler's), the customer's own row keeps its logprobs
    expected_batch = dict(batch, target_tokens=[honest[0], honest[1], own])
    log_probs = tl._target_logprobs(args, expected_batch, logits.detach())
    total = 0.0
    for i, (lp, sampling, adv) in enumerate(zip(log_probs, batch["rollout_log_probs"], batch["advantages"])):
        ratio = torch.exp(lp - sampling)
        if i in (0, 1):
            ratio = torch.ones_like(ratio)
        keep = 1.0 if gates[i][0] else 0.0
        total = total - (ratio * torch.tensor(adv)).sum() * keep
    torch.testing.assert_close(loss.detach(), total)


def test_a_rejected_datum_trains_nothing(args):
    logits = _logits().requires_grad_(True)
    batch = _batch("ppo", [])
    honest = _honest(args, batch, logits.detach())
    # tokens far from the draw: worst-scored ids, gaps over the tolerance
    rows = tl._target_logprobs(args, dict(batch, target_tokens=honest), logits.detach())
    assert rows  # the forward runs
    batch["target_tokens"] = [honest[0], [(t + VOCAB // 2) % VOCAB for t in honest[1]], batch["target_tokens"][2]]
    loss, log = loss_hub.get_loss_function(args, "ppo")(args, batch, logits, None)
    gates = {int(o["sample_index"]): o["gate"].tolist() for o in log["per_datum"]}
    assert gates[1][0] == 0.0 and gates[1][5] > rg.RL_GAP_TOLERANCE
    loss.backward()
    start = SHAPES[0][0]
    datum1 = logits.grad[0, start:start + SHAPES[1][0]]
    assert datum1.abs().sum().item() == 0.0, "a rejected datum contributes no gradient"


def test_samples_are_verified_at_their_own_temperature(args):
    logits = _logits().requires_grad_(True)
    batch = _batch("importance_sampling", [])
    batch["draw_temperature"] = [[0.7] * 8, [1.0] * 8, [1.0] * 6]
    hot = _honest(args, batch, logits.detach())
    batch["target_tokens"] = [hot[0], hot[1], batch["target_tokens"][2]]
    _, log = loss_hub.get_loss_function(args, "importance_sampling")(args, batch, logits, None)
    gates = {int(o["sample_index"]): o["gate"].tolist() for o in log["per_datum"]}
    assert gates[0][3:5] == [8.0, 8.0], "drawn at 0.7, verified at 0.7"
    # the gate scaled datum 0's logits by 1/0.7: its picks equal a direct draw at that temperature
    rows = logits.detach()[0, SHAPES[0][0] - SHAPES[0][1] - 1:SHAPES[0][0] - 1]
    direct = rg.gate_rows(rows, torch.tensor(batch["draw_keys"][0]), torch.tensor(hot[0]),
                          torch.ones(8, dtype=torch.bool), vocab_start=0, n_valid=VOCAB, temperature=0.7)
    assert direct["vstar"].tolist() == hot[0]


def test_custom_loss_backward_drops_rejected_rows_without_substituting(args):
    """forward_backward_custom's second pass: cross_entropy, weights = the client's gradient on the miner's tokens."""
    logits = _logits().requires_grad_(True)
    batch = _batch("cross_entropy", [])
    batch["loss_weights"] = [[1.0] * r for _, r in SHAPES]
    honest = _honest(args, batch, logits.detach())
    one_off = list(honest[0])
    one_off[2] = (one_off[2] + 1) % VOCAB
    far = [(t + VOCAB // 2) % VOCAB for t in honest[1]]
    batch["target_tokens"] = [one_off, far, batch["target_tokens"][2]]

    seen = {}
    real = tl._target_logprobs

    def spy(a, b, lg):
        seen["targets"] = [list(t) for t in b["target_tokens"]]
        return real(a, b, lg)

    tl._target_logprobs, saved = spy, tl._target_logprobs
    try:
        loss, log = loss_hub.get_loss_function(args, "cross_entropy")(args, batch, logits, None)
    finally:
        tl._target_logprobs = saved
    assert seen["targets"][0] == one_off, "no substitution: the client's gradient is on the miner's tokens"
    gates = {int(o["sample_index"]): o["gate"].tolist() for o in log["per_datum"]}
    assert gates[1][0] == 0.0
    loss.backward()
    start = SHAPES[0][0]
    assert logits.grad[0, start:start + SHAPES[1][0]].abs().sum().item() == 0.0


def test_a_miners_logprobs_never_reach_the_loss(args):
    """Lying logprobs on honest tokens change nothing: the loss reads the training forward's logprobs."""
    logits = _logits().requires_grad_(True)
    batch = _batch("ppo", [])
    honest = _honest(args, batch, logits.detach())
    batch["target_tokens"] = [honest[0], honest[1], batch["target_tokens"][2]]
    fn = loss_hub.get_loss_function(args, "ppo")
    loss, _ = fn(args, batch, logits, None)
    lying = dict(batch, rollout_log_probs=[torch.full_like(lp, -10.0) for lp in batch["rollout_log_probs"][:2]]
                 + [batch["rollout_log_probs"][2]])
    lied, _ = fn(args, lying, logits.detach().requires_grad_(True), None)
    torch.testing.assert_close(lied, loss.detach())
