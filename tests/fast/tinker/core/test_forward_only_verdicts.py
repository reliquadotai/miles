"""A forward-only pass records sample verdicts only when its loss_fn_config asks (record_verdicts)."""

import asyncio
from contextlib import suppress

import pytest
from tests.fast.tinker.core.test_sample_verification import DrawingBackend, _rl, _sample
from tests.fast.tinker.harness import await_settled, created_model, fb_payload, make_config

from miles.tinker.core.service import TinkerService


class GateBackend(DrawingBackend):
    async def forward_only(self, batch_id, slot_datums, loss_fn, loss_fn_config):
        self._record("forward_only", slot_datums=slot_datums, loss_fn=loss_fn, loss_fn_config=dict(loss_fn_config))
        return await DrawingBackend.forward_backward(self, batch_id, slot_datums, loss_fn, loss_fn_config)


@pytest.fixture
async def service(tmp_path):
    gateway = TinkerService(GateBackend(), make_config(tmp_path, verify_samples=True))
    task = asyncio.create_task(gateway.run())
    try:
        yield gateway
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def _datums():
    return [_rl([1, 2, 7, 8, 9]), _rl([1, 2, 7, 8, 4])]


async def _run(service, model_id, seq, op, config, loss="importance_sampling"):
    payload = fb_payload(model_id, seq, _datums(), loss) | {"loss_fn_config": config}
    request_id = service.submit("tenant", op, payload)
    return await await_settled(service, "tenant", request_id)


async def test_flagged_forward_only_records_verdicts(service):
    ids = await _sample(service)
    model_id = await created_model(service)
    await _run(service, model_id, 1, "forward_only", {"record_verdicts": True})
    call = service.backend.named("forward_only")[0]
    assert [d["draw_mask"] for _, d in call["slot_datums"]] == [[0, 1, 1, 1], [0, 1, 1, 1]]
    verdicts = {v["sample_id"]: v for v in service.sample_verdicts}
    assert set(verdicts) == set(ids)
    assert verdicts[ids[0]]["paid"] is True and verdicts[ids[1]]["paid"] is False
    assert not service.routing_stats


async def test_flag_is_stripped_before_the_loss(service):
    await _sample(service)
    model_id = await created_model(service)
    await _run(service, model_id, 1, "forward_only", {"record_verdicts": True})
    assert "record_verdicts" not in service.backend.named("forward_only")[0]["loss_fn_config"]


async def test_unflagged_forward_only_is_untouched(service):
    await _sample(service)
    model_id = await created_model(service)
    future = await _run(service, model_id, 1, "forward_only", {})
    call = service.backend.named("forward_only")[0]
    assert all("draw_mask" not in d for _, d in call["slot_datums"])
    assert not service.sample_verdicts
    assert future.result["outputs"][0]["loss"] == 1.0


async def test_flag_false_or_non_verified_loss_is_ignored(service):
    await _sample(service)
    model_id = await created_model(service)
    await _run(service, model_id, 1, "forward_only", {"record_verdicts": False})
    assert not service.sample_verdicts
    assert "record_verdicts" not in service.backend.named("forward_only")[0]["loss_fn_config"]


async def test_forward_only_verdict_never_blocks_the_training_one(service):
    await _sample(service)
    model_id = await created_model(service)
    await _run(service, model_id, 1, "forward_only", {"record_verdicts": True})
    assert len(service.sample_verdicts) == 2
    await _run(service, model_id, 2, "forward_backward", {})
    assert len(service.sample_verdicts) == 4
    await _run(service, model_id, 3, "forward_only", {"record_verdicts": True})
    assert len(service.sample_verdicts) == 4, "a flagged pass skips samples already verdicted"


async def test_flagged_and_plain_forward_only_never_share_a_batch(service):
    await _sample(service)
    model_id = await created_model(service)
    plain = service.submit("tenant", "forward_only", fb_payload(model_id, 1, _datums(), "importance_sampling"))
    flagged = service.submit("tenant", "forward_only", fb_payload(model_id, 2, _datums(), "importance_sampling")
                             | {"loss_fn_config": {"record_verdicts": True}})
    for rid in (plain, flagged):
        await await_settled(service, "tenant", rid)
    calls = service.backend.named("forward_only")
    assert len(calls) == 2
    marked = [all("draw_mask" in d for _, d in c["slot_datums"]) for c in calls]
    assert sorted(marked) == [False, True]
    assert len(service.sample_verdicts) == 2


async def test_flagged_after_plain_in_either_order_does_not_fail(service):
    await _sample(service)
    model_id = await created_model(service)
    flagged_cfg = {"loss_fn_config": {"record_verdicts": True}}
    for seq, cfg in ((1, flagged_cfg), (2, {}), (3, {}), (4, flagged_cfg)):
        rid = service.submit("tenant", "forward_only", fb_payload(model_id, seq, _datums(), "importance_sampling") | cfg)
        future = await await_settled(service, "tenant", rid)
        assert future.error is None
