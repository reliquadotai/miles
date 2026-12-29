"""Tinker mode: miner samples registered at sample time, marked in training datums, verdicts recorded for pay."""

import asyncio
from contextlib import suppress

import pytest
from tests.fast.tinker.harness import FakeBackend, await_settled, created_model, fb_payload, make_config

from miles.tinker.core.future import FAILED
from miles.tinker.core.service import TinkerService


class DrawingBackend(FakeBackend):
    """Samples carry one draw key per token; forward_backward reports a verdict, a gap of 5 on the second datum."""

    async def sample(self, payload, lora_name, lora_path=None):
        self._record("sample", payload=payload)
        return {"sequences": [
            {"tokens": [7, 8, 9], "logprobs": [0.0] * 3, "stop_reason": "stop", "draw_keys": [71, 72, 73],
             "draw_meta": {"miner": "m1"}},
            {"tokens": [7, 8, 4], "logprobs": [0.0] * 3, "stop_reason": "stop", "draw_keys": [81, 82, 83],
             "draw_meta": {"miner": "m2"}},
        ][: payload["num_samples"]]}

    async def forward_backward(self, batch_id, slot_datums, loss_fn, loss_fn_config):
        self._record("forward_backward", slot_datums=slot_datums, loss_fn=loss_fn)
        return self._verdicts(slot_datums)

    async def forward_only(self, batch_id, slot_datums, loss_fn, loss_fn_config):
        self._record("forward_only", slot_datums=slot_datums, loss_fn=loss_fn)
        return self._verdicts(slot_datums)

    def _verdicts(self, slot_datums):
        out = []
        for i, (_, d) in enumerate(slot_datums):
            gap = [0.0] * d["target_len"]
            if i == 1:
                gap[-1] = 5.0
            stochastic = [0.0] + [1.0] * (d["target_len"] - 1)
            match = [0.0 if g > 0 else 1.0 for g in gap]
            out.append({"loss": 1.0, "logprobs": [0.0] * d["target_len"], "gap": gap, "stochastic": stochastic,
                        "match": match,
                        "gate": [1.0, 0, 0, 3, 3 - (i == 1), 5.0 * (i == 1), -1, float(i == 1)]})
        return out


@pytest.fixture
async def service(tmp_path):
    gateway = TinkerService(DrawingBackend(), make_config(tmp_path, verify_samples=True))
    task = asyncio.create_task(gateway.run())
    try:
        yield gateway
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def _rl(tokens):
    n = len(tokens) - 1
    return {"tokens": tokens, "target_tokens": tokens[1:], "target_len": n,
            "sampling_logprobs": [0.0] * n, "advantages": [1.0] * n}


async def _sample(service, tenant="tenant"):
    request_id, ids = service.submit_sample(tenant, {
        "num_samples": 2, "prompt_tokens": [1, 2], "sampling_params": {"max_tokens": 3}})
    await await_settled(service, tenant, request_id)
    return ids


async def test_samples_are_marked_and_their_verdicts_recorded(service):
    ids = await _sample(service)
    model_id = await created_model(service)
    own = _rl([1, 2, 5, 5, 5])  # the customer's own tokens
    datums = [_rl([1, 2, 7, 8, 9]), _rl([1, 2, 7, 8, 4]), own]
    request_id = service.submit("tenant", "forward_backward", fb_payload(model_id, 1, datums, "importance_sampling"))
    await await_settled(service, "tenant", request_id)

    sent = [d for _, d in service.backend.named("forward_backward")[0]["slot_datums"]]
    assert [d["draw_mask"] for d in sent] == [[0, 1, 1, 1], [0, 1, 1, 1], [0, 0, 0, 0]]
    assert sent[0]["draw_keys"] == [0, 71, 72, 73] and sent[1]["draw_keys"] == [0, 81, 82, 83]
    verdicts = {v["sample_id"]: v for v in service.sample_verdicts}
    assert set(verdicts) == set(ids)
    assert verdicts[ids[0]] | {} == {"sample_id": ids[0], "meta": {"miner": "m1"}, "tokens": 3, "admitted": True,
                                     "max_gap": 0.0, "n_stoch": 3, "m_stoch": 3, "substituted": 0, "paid": True}
    assert verdicts[ids[1]]["paid"] is False and verdicts[ids[1]]["max_gap"] == 5.0, "gap over pay_gap: unpaid"
    assert (verdicts[ids[1]]["n_stoch"], verdicts[ids[1]]["m_stoch"]) == (3, 2)


async def test_a_client_cannot_mark_positions_itself(service):
    model_id = await created_model(service)
    forged = _rl([1, 2, 7, 8, 9]) | {"draw_keys": [1, 2, 3, 4], "draw_mask": [1.0] * 4}
    request_id = service.submit("tenant", "forward_backward", fb_payload(model_id, 1, [forged], "ppo"))
    future = await await_settled(service, "tenant", request_id)
    assert (future.state, future.error_category) == (FAILED, "user")
    assert "does not read" in future.error
    assert service.backend.named("forward_backward") == [] and list(service.sample_verdicts) == []


async def test_another_tenants_samples_are_never_matched(service):
    await _sample(service, tenant="other")
    model_id = await created_model(service)
    request_id = service.submit(
        "tenant", "forward_backward", fb_payload(model_id, 1, [_rl([1, 2, 7, 8, 9])], "importance_sampling"))
    await await_settled(service, "tenant", request_id)
    assert not any(service.backend.named("forward_backward")[0]["slot_datums"][0][1]["draw_mask"])


async def test_the_custom_loss_backward_is_marked_too(service):
    """forward_backward_custom sends a cross_entropy pass whose weights are the client's gradient."""
    await _sample(service)
    model_id = await created_model(service)
    d = {"tokens": [1, 2, 7, 8, 9], "target_tokens": [2, 7, 8, 9], "target_len": 4, "weights": [1.0] * 4}
    request_id = service.submit("tenant", "forward_backward", fb_payload(model_id, 1, [d], "cross_entropy"))
    await await_settled(service, "tenant", request_id)
    assert service.backend.named("forward_backward")[0]["slot_datums"][0][1]["draw_mask"] == [0, 1, 1, 1]


async def test_a_forward_only_pass_is_never_marked(service):
    await _sample(service)
    model_id = await created_model(service)
    d = {"tokens": [1, 2, 7, 8, 9], "target_tokens": [2, 7, 8, 9], "target_len": 4, "weights": [1.0] * 4}
    request_id = service.submit("tenant", "forward_only", fb_payload(model_id, 1, [d], "cross_entropy"))
    await await_settled(service, "tenant", request_id)
    assert "draw_mask" not in service.backend.named("forward_only")[0]["slot_datums"][0][1]


async def test_a_constant_reward_group_is_verified_and_paid_without_a_backward(tmp_path):
    service = TinkerService(
        DrawingBackend(), make_config(tmp_path, verify_samples=True, skip_zero_gradient_backward=True))
    task = asyncio.create_task(service.run())
    try:
        ids = await _sample(service)
        model_id = await created_model(service)
        constant = [_rl(tokens) | {"advantages": [0.0] * 4} for tokens in ([1, 2, 7, 8, 9], [1, 2, 7, 8, 4])]
        datums = [constant[0], _rl([1, 2, 5, 5, 5]), constant[1]]
        request_id = service.submit("tenant", "forward_backward", fb_payload(model_id, 1, datums, "ppo"))
        settled = await await_settled(service, "tenant", request_id)
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    def sent(name):
        return [d["tokens"] for _, d in service.backend.named(name)[0]["slot_datums"]]

    assert sent("forward_backward") == [[1, 2, 5, 5, 5]]
    assert sent("forward_only") == [[1, 2, 7, 8, 9], [1, 2, 7, 8, 4]]
    assert settled.result["op"] == "forward_backward"
    assert [o["gap"][-1] for o in settled.result["outputs"]] == [0.0, 0.0, 5.0], "outputs in the request's order"
    assert {v["sample_id"]: v["paid"] for v in service.sample_verdicts} == {ids[0]: True, ids[1]: False}
