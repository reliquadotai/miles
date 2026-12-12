"""Automatic saves every 30 minutes of training, and the final save when the order stops."""

import asyncio
import time
from contextlib import suppress

import httpx
import pytest
from tests.fast.tinker.core.test_service_mirror import FakeMirror
from tests.fast.tinker.harness import ADAM, FakeBackend, await_settled, created_model, datum, fb_payload, make_config

from miles.tinker.core import service as service_module
from miles.tinker.core.future import DONE
from miles.tinker.core.service import AUTO_SAVE_EVERY_S, AUTO_SAVES_KEPT, TinkerService
from miles.tinker.core.types import MirrorError, UserInputError
from miles.tinker.core.utils import resolve_checkpoint_dir
from miles.tinker.server.app import build_app, internal_token


async def _running(tmp_path, mirror=..., **config):
    mirror = FakeMirror() if mirror is ... else mirror
    service = TinkerService(FakeBackend(), make_config(tmp_path, **config), mirror=mirror)
    return service, mirror, asyncio.create_task(service.run())


async def _stop(task):
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task


@pytest.fixture
async def mirrored(tmp_path):
    service, mirror, task = await _running(tmp_path)
    try:
        yield service, mirror
    finally:
        await _stop(task)


class _Steps:
    """Seq ids for one model's commands."""

    def __init__(self, service, model_id):
        self.service, self.model_id, self.seq = service, model_id, 0

    async def run(self, op, payload):
        self.seq += 1
        request_id = self.service.submit("tenant", op, payload | {"model_id": self.model_id, "seq_id": self.seq})
        future = await await_settled(self.service, "tenant", request_id)
        assert future.state == DONE, future.error
        return future

    async def step(self):
        await self.run("forward_backward", fb_payload(self.model_id, 0, [datum()]))
        await self.run("optim_step", {"adam_params": ADAM})


async def _due(service, after_s=AUTO_SAVE_EVERY_S):
    """Queue the automatic saves due ``after_s`` from now; wait for them."""
    futures = service._queue_due_auto_saves(time.monotonic() + after_s)
    for future in futures:
        await asyncio.wait_for(future.settled.wait(), 2)
        assert future.state == DONE, future.error
    return futures


def _committed(service, model_id, kind, name):
    path = resolve_checkpoint_dir(service.config.checkpoint_root, model_id, kind, name)
    return service.backend.resolve_checkpoint_files(str(path.rsplit("/", 1)[0]), name, None)


def _uploads(mirror):
    return [(u["model_id"], u["kind"], u["name"]) for u in mirror.uploads]


async def test_an_auto_save_every_1800_s_only_after_a_step(mirrored):
    service, mirror = mirrored
    assert AUTO_SAVE_EVERY_S == 1800.0
    model_id = await created_model(service)
    steps = _Steps(service, model_id)

    assert await _due(service) == [], "no optimizer step since its creation"
    await steps.step()
    assert await _due(service, AUTO_SAVE_EVERY_S - 5) == [], "the clock runs from the model's creation"
    assert len(await _due(service)) == 1
    assert _uploads(mirror) == [(model_id, "auto", "1")]
    # the same format as the final save: the official export where the family has it
    assert sorted(_committed(service, model_id, "auto", "1")["files"]) == [
        "adapter_config.json", "adapter_model.safetensors"]
    assert await _due(service) == [], "no optimizer step since the last save"

    await steps.step()
    await steps.step()
    # a customer's named save restarts the clock and holds step 3
    await steps.run("save_weights_external", {"name": "mine", "ttl_seconds": None, "age_encryption_recipients": []})
    assert await _due(service) == []
    await steps.step()
    assert await _due(service, AUTO_SAVE_EVERY_S - 5) == [], "30 minutes from the customer's save"
    assert len(await _due(service)) == 1
    assert _uploads(mirror)[-1] == (model_id, "auto", "4")


async def test_auto_saves_use_the_sampler_format_without_the_official_export(tmp_path):
    service, mirror, task = await _running(tmp_path, exports_tinker_names=False)
    try:
        model_id = await created_model(service)
        await _Steps(service, model_id).step()
        await _due(service)
        assert _uploads(mirror) == [(model_id, "auto", "1")]
        assert service.backend.named("export_slot") and not service.backend.named("export_external")
    finally:
        await _stop(task)


async def test_auto_saves_are_off_without_a_mirror(tmp_path):
    service, _, task = await _running(tmp_path, mirror=None)
    try:
        model_id = await created_model(service)
        await _Steps(service, model_id).step()
        assert await _due(service) == []
    finally:
        await _stop(task)


async def test_the_auto_saver_runs_on_its_own(tmp_path, monkeypatch):
    monkeypatch.setattr(service_module, "AUTO_SAVE_EVERY_S", 0.0)
    monkeypatch.setattr(service_module, "_AUTO_SAVE_CHECK_S", 0.01)
    service, mirror, task = await _running(tmp_path)
    try:
        model_id = await created_model(service)
        await _Steps(service, model_id).step()
        for _ in range(200):
            if mirror.uploads:
                break
            await asyncio.sleep(0.01)
        assert _uploads(mirror) == [(model_id, "auto", "1")]
    finally:
        await _stop(task)


async def test_only_two_auto_saves_kept(mirrored):
    service, mirror = mirrored
    assert AUTO_SAVES_KEPT == 2
    model_id = await created_model(service)
    steps = _Steps(service, model_id)
    await steps.run("save_state", {"name": "1", "overwrite": False, "ttl_seconds": None})
    for _ in range(3):
        await steps.step()
        await _due(service)
    assert [n for _, k, n in _uploads(mirror) if k == "auto"] == ["1", "2", "3"]
    assert mirror.deletes == [(model_id, "auto", "1")]
    assert _committed(service, model_id, "auto", "1") is None
    assert _committed(service, model_id, "auto", "2") is not None
    assert _committed(service, model_id, "auto", "3") is not None
    assert _committed(service, model_id, "weights", "1") is not None, "a customer's save is never touched"

    # a failed delete keeps the old save; the next automatic save retries it
    real_delete = mirror.delete

    async def down(*args):
        raise MirrorError("down")

    mirror.delete = down
    await steps.step()
    await _due(service)
    assert _committed(service, model_id, "auto", "2") is not None
    mirror.delete = real_delete
    await steps.step()
    await _due(service)
    assert mirror.deletes[-2:] == [(model_id, "auto", "2"), (model_id, "auto", "3")]
    # a customer may delete an automatic save; the next prune skips it
    await service.delete_checkpoint("tenant", model_id, "auto/4")
    await steps.step()
    await _due(service)
    assert [n for _, k, n in _uploads(mirror) if k == "auto"][-2:] == ["5", "6"]
    assert _committed(service, model_id, "auto", "5") is not None
    assert _committed(service, model_id, "auto", "6") is not None


async def test_final_save_skips_a_model_whose_last_save_holds_its_last_step(mirrored):
    service, mirror = mirrored
    held = await created_model(service)
    stale = await created_model(service)
    held_steps = _Steps(service, held)
    await held_steps.step()
    await held_steps.run("save_weights_external", {"name": "x", "ttl_seconds": None, "age_encryption_recipients": []})
    stale_steps = _Steps(service, stale)
    await stale_steps.step()
    await _due(service)  # auto/1 holds stale's step 1
    await stale_steps.step()
    uploads = len(mirror.uploads)

    assert sorted(await service.final_save()) == sorted([held, stale])
    assert _uploads(mirror)[uploads:] == [(stale, "auto", "final")]
    # the final save's format: the official export where the family has it
    assert sorted(_committed(service, stale, "auto", "final")["files"]) == [
        "adapter_config.json", "adapter_model.safetensors"]
    # a second call (the wrapper's retry) saves nothing more and reports the same models
    assert sorted(await service.final_save()) == sorted([held, stale])
    assert len(mirror.uploads) == uploads + 1


async def test_final_save_uses_the_sampler_format_without_the_official_export(tmp_path):
    service, mirror, task = await _running(tmp_path, exports_tinker_names=False)
    try:
        model_id = await created_model(service)
        await _Steps(service, model_id).step()
        assert await service.final_save() == [model_id]
        assert _uploads(mirror) == [(model_id, "auto", "final")]
        assert service.backend.named("export_slot") and not service.backend.named("export_external")
    finally:
        await _stop(task)


async def test_a_failed_final_save_fails_the_call_and_is_retried(mirrored):
    service, mirror = mirrored
    model_id = await created_model(service)
    await _Steps(service, model_id).step()
    mirror.fail = MirrorError("down")
    with pytest.raises(service_module.FinalSaveError, match="down"):
        await service.final_save()
    mirror.fail = None
    assert await service.final_save() == [model_id]
    assert _uploads(mirror) == [(model_id, "auto", "final")]


async def test_the_final_save_never_touches_a_customer_save(mirrored):
    service, mirror = mirrored
    model_id = await created_model(service)
    steps = _Steps(service, model_id)
    await steps.step()
    await steps.run("save_weights_external", {"name": "final", "ttl_seconds": None, "age_encryption_recipients": []})
    await steps.run("save_weights_for_sampler", {"sampler_path": "final", "ttl_seconds": None})
    customer = {k: _committed(service, model_id, k, "final")["commit_id"] for k in ("external_weights", "sampler_weights")}
    for _ in range(3):
        await steps.step()
        await _due(service)
    await steps.step()
    assert await service.final_save() == [model_id]
    assert _uploads(mirror)[-1] == (model_id, "auto", "final")
    assert {k: _committed(service, model_id, k, "final")["commit_id"] for k in customer} == customer
    assert not [d for d in mirror.deletes if d[2] == "final"], "retention never deletes a final save"
    assert _committed(service, model_id, "auto", "final") is not None


async def test_training_is_refused_after_the_final_save(mirrored):
    service, mirror = mirrored
    model_id = await created_model(service)
    steps = _Steps(service, model_id)
    await steps.step()
    await steps.run("save_weights_for_sampler", {"sampler_path": "s", "ttl_seconds": None})
    await steps.run("save_weights_external", {"name": "e", "ttl_seconds": None, "age_encryption_recipients": []})
    await service.final_save()

    refused = [
        ("forward_backward", fb_payload(model_id, 0, [datum()])),
        ("optim_step", {"adam_params": ADAM}),
        ("save_state", {"name": "late", "overwrite": False, "ttl_seconds": None}),
        ("save_weights_external", {"name": "late", "ttl_seconds": None, "age_encryption_recipients": []}),
    ]
    for op, payload in refused:
        with pytest.raises(UserInputError, match="order has stopped"):
            service.submit("tenant", op, payload | {"model_id": model_id, "seq_id": 99})
    with pytest.raises(UserInputError, match="order has stopped"):
        await created_model(service)
    assert await _due(service) == [], "no automatic save after the final one"

    # sampling and downloads keep working
    request_id, _ = service.submit_sample("tenant", {
        "model_path": f"tinker://{model_id}/sampler_weights/s", "prompt_tokens": [1, 2], "num_samples": 1,
        "sampling_params": {"max_tokens": 4}})
    assert (await await_settled(service, "tenant", request_id)).state == DONE
    urls = await service.external_weights_urls("tenant", model_id, "external_weights/e", "http://gw/")
    assert urls["urls"]


async def test_final_save_route_needs_the_wrappers_token_from_this_host(service):
    model_id = await created_model(service)

    async def post(token="s3cret", client=("127.0.0.1", 50000), headers=None, configured="s3cret"):
        app = build_app(service, internal_token=configured)
        transport = httpx.ASGITransport(app=app, client=client)
        auth = {"Authorization": f"Bearer {token}"} if token is not None else {}
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as http:
            return await http.post("/internal/final_save", headers=auth | (headers or {}))

    assert (await post(token=None)).status_code == 403
    assert (await post(token="wrong")).status_code == 403
    assert (await post(configured=None)).status_code == 403, "no token configured: the route is off"
    assert (await post(token="", configured=None)).status_code == 403
    assert (await post(client=("203.0.113.5", 50000))).status_code == 403
    # the public tunnel connects from loopback too, and says so in its headers
    assert (await post(headers={"cf-connecting-ip": "203.0.113.5"})).status_code == 403
    assert (await post(headers={"x-forwarded-for": "203.0.113.5"})).status_code == 403
    assert service.models[model_id] and not service.stopped, "a refused call stops nothing"

    reply = await post(client=("::1", 50000))
    assert reply.status_code == 200 and reply.json() == {"model_ids": [model_id]}


def test_the_token_comes_from_the_environment():
    assert internal_token({"RELIQUARY_TINKER_INTERNAL_TOKEN": " t "}) == "t"
    assert internal_token({"RELIQUARY_TINKER_INTERNAL_TOKEN": ""}) is None
    assert internal_token({}) is None


async def test_an_auto_save_waits_behind_the_models_queued_step(mirrored):
    service, mirror = mirrored
    model_id = await created_model(service)
    steps = _Steps(service, model_id)
    await steps.step()
    service.backend.calls.clear()
    # queued in the same tick as the step's commands: the dispatcher has not run any of them yet
    fb = service.submit("tenant", "forward_backward", fb_payload(model_id, 3, [datum()]))
    optim = service.submit("tenant", "optim_step", {"model_id": model_id, "seq_id": 4, "adam_params": ADAM})
    [auto] = service._queue_due_auto_saves(time.monotonic() + AUTO_SAVE_EVERY_S)
    await asyncio.wait_for(auto.settled.wait(), 2)
    assert auto.state == DONE
    for request_id in (fb, optim):
        assert (await await_settled(service, "tenant", request_id)).state == DONE
    assert [name for name, _ in service.backend.calls] == ["forward_backward", "optim_step", "export_external"]
    assert _uploads(mirror) == [(model_id, "auto", "2")], "saved after the step it waited for"


async def test_a_failed_auto_save_is_retried_a_period_later(mirrored):
    service, mirror = mirrored
    model_id = await created_model(service)
    await _Steps(service, model_id).step()
    # trained for hours with no save: due now
    service.models[model_id].last_save_at -= 10 * AUTO_SAVE_EVERY_S
    mirror.fail = MirrorError("down")
    [failed] = service._queue_due_auto_saves(time.monotonic())
    await asyncio.wait_for(failed.settled.wait(), 2)
    assert failed.state != DONE
    mirror.fail = None
    assert await _due(service, 0) == [], "not retried on the next check"
    assert await _due(service, AUTO_SAVE_EVERY_S - 5) == [], "no retry before a full period after the attempt"
    assert len(await _due(service)) == 1
    assert _uploads(mirror) == [(model_id, "auto", "1")]


async def test_final_save_skips_a_model_whose_slot_is_not_initialized(mirrored):
    service, mirror = mirrored
    model_id = await created_model(service)
    await _Steps(service, model_id).step()
    service.models[model_id].slot_initialized = False
    assert await service.final_save() == [model_id], "still reported"
    assert mirror.uploads == [] and not service.backend.named("export_external")


async def test_final_save_fails_commands_parked_for_a_refused_seq_id(mirrored):
    service, _ = mirrored
    model_id = await created_model(service)
    # seq 2 waits for seq 1, which the stop will refuse
    parked = service.submit("tenant", "optim_step", {"model_id": model_id, "seq_id": 2, "adam_params": ADAM})
    await service.final_save()
    future = await await_settled(service, "tenant", parked)
    assert future.state != DONE and "order has stopped" in future.error and future.error_category == "user"
    assert service.scheduler.model_queue(model_id).pending_by_seq == {}


async def test_final_save_reports_the_market_model_ids(mirrored):
    """The market's index keys models by their bucket segment (':' -> '..'), so the final-done list must too."""
    service, _ = mirrored
    source = await created_model(service)
    steps = _Steps(service, source)
    await steps.step()
    saved = await steps.run("save_state", {"name": "x", "overwrite": False, "ttl_seconds": None})
    # the SDK's load_weights creates a model under its own id, ``<session>:train:<seq>``
    request_id, model_id = service.create_model_via_load("tenant", {
        "session_id": service.models[source].session_id, "model_seq_id": 7, "base_model": None,
        "path": saved.result["path"], "optimizer": False, "weights_access_token": None})
    assert (await await_settled(service, "tenant", request_id)).state == DONE
    assert ":" in model_id
    await _Steps(service, model_id).step()
    assert sorted(await service.final_save()) == sorted([source, model_id.replace(":", "..")])


@pytest.mark.parametrize("save", [
    ("save_weights_external", {"name": "x", "ttl_seconds": 3600, "age_encryption_recipients": []}),
    ("save_state", {"name": "x", "overwrite": False, "ttl_seconds": 3600}),
    ("save_weights_for_sampler", {"sampler_path": "x", "ttl_seconds": 3600}),
])
async def test_a_save_with_a_ttl_never_holds_the_last_state(mirrored, save):
    """It may expire before the delivery: the final save still runs."""
    service, mirror = mirrored
    model_id = await created_model(service)
    steps = _Steps(service, model_id)
    await steps.step()
    await steps.run(*save)
    await service.final_save()
    assert _uploads(mirror)[-1] == (model_id, "auto", "final")


async def test_a_ttl_set_later_on_the_last_save_lets_the_final_save_run(mirrored):
    service, mirror = mirrored
    model_id = await created_model(service)
    steps = _Steps(service, model_id)
    await steps.step()
    await steps.run("save_state", {"name": "x", "overwrite": False, "ttl_seconds": None})
    await service.set_checkpoint_ttl("tenant", model_id, "weights/x", 3600)
    await service.final_save()
    assert _uploads(mirror)[-1] == (model_id, "auto", "final")
