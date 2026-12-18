"""Forward-only passes with a verified loss record sample verdicts, once per sample."""

import asyncio
from contextlib import suppress

import pytest
from tests.fast.tinker.core.test_sample_verification import DrawingBackend, _rl, _sample
from tests.fast.tinker.harness import await_settled, created_model, fb_payload, make_config

from miles.tinker.core.service import TinkerService


class GateBackend(DrawingBackend):
    async def forward_only(self, batch_id, slot_datums, loss_fn, loss_fn_config):
        self._record("forward_only", slot_datums=slot_datums, loss_fn=loss_fn)
        out = await DrawingBackend.forward_backward(self, batch_id, slot_datums, loss_fn, loss_fn_config)
        for o in out:
            o["routing_over"] = [0.0]
        return out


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


async def test_forward_only_records_verdicts(service):
    ids = await _sample(service)
    model_id = await created_model(service)
    datums = [_rl([1, 2, 7, 8, 9]), _rl([1, 2, 7, 8, 4])]
    request_id = service.submit("tenant", "forward_only", fb_payload(model_id, 1, datums, "importance_sampling"))
    await await_settled(service, "tenant", request_id)

    sent = [d for _, d in service.backend.named("forward_only")[0]["slot_datums"]]
    assert [d["draw_mask"] for d in sent] == [[0, 1, 1, 1], [0, 1, 1, 1]]
    verdicts = {v["sample_id"]: v for v in service.sample_verdicts}
    assert set(verdicts) == set(ids)
    assert all(v["admitted"] for v in verdicts.values())
    assert verdicts[ids[0]]["paid"] is True and verdicts[ids[1]]["paid"] is False
    assert not service.routing_stats


async def test_forward_only_then_train_no_double_verdict(service):
    await _sample(service)
    model_id = await created_model(service)
    datums = [_rl([1, 2, 7, 8, 9]), _rl([1, 2, 7, 8, 4])]
    for seq, op in ((1, "forward_only"), (2, "forward_backward")):
        request_id = service.submit("tenant", op, fb_payload(model_id, seq, datums, "importance_sampling"))
        await await_settled(service, "tenant", request_id)
        assert len(service.sample_verdicts) == 2, f"after {op}"
