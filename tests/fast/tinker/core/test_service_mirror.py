"""A named save is acknowledged only once mirrored; downloads, deletes and expiry go through the mirror."""

import asyncio
import time
from contextlib import suppress
from pathlib import Path

import pytest
from tests.fast.tinker.harness import FakeBackend, await_settled, created_model, make_config

from miles.tinker.core.future import DONE, FAILED, PENDING
from miles.tinker.core.service import TinkerService
from miles.tinker.core.types import MirrorError, NotFoundError, UserInputError
from miles.tinker.core.utils import resolve_checkpoint_dir


class FakeMirror:
    def __init__(self):
        self.uploads: list[dict] = []
        self.deletes: list[tuple[str, str, str]] = []
        self.reads: list[tuple] = []
        self.gate: asyncio.Event | None = None
        self.fail: MirrorError | None = None
        self.read_failure: MirrorError | None = None

    async def upload(self, model_id, kind, name, commit_id, root_dir, files, *, ttl_seconds, created_at):
        if self.gate is not None:
            await self.gate.wait()
        if self.fail is not None:
            raise self.fail
        # the files are on disk while they upload
        assert all((Path(root_dir) / f).is_file() for f in files)
        self.uploads.append({"model_id": model_id, "kind": kind, "name": name, "commit_id": commit_id, "files": list(files), "ttl_seconds": ttl_seconds, "created_at": created_at})
        return {"ok": True}

    async def checkpoint_urls(self, model_id, kind, name, commit_id, files):
        if self.read_failure is not None:
            raise self.read_failure
        self.reads.append((model_id, kind, name, commit_id))
        return {f: f"https://bucket/{model_id}/{kind}/{name}/{commit_id}/{f}?sig" for f in files}

    async def delete(self, model_id, kind, name):
        if self.fail is not None:
            raise self.fail
        self.deletes.append((model_id, kind, name))


@pytest.fixture
async def mirrored(tmp_path):
    mirror = FakeMirror()
    gateway = TinkerService(FakeBackend(), make_config(tmp_path), mirror=mirror)
    run_task = asyncio.create_task(gateway.run())
    try:
        yield gateway, mirror
    finally:
        run_task.cancel()
        with suppress(asyncio.CancelledError):
            await run_task


def _save_state(model_id, seq_id, name, **kw):
    return {"model_id": model_id, "seq_id": seq_id, "name": name, "overwrite": False, "ttl_seconds": None} | kw


def _external(model_id, seq_id, name, **kw):
    return {"model_id": model_id, "seq_id": seq_id, "name": name, "ttl_seconds": None, "age_encryption_recipients": []} | kw


def _committed(service, model_id, kind, name):
    root = Path(resolve_checkpoint_dir(service.config.checkpoint_root, model_id, kind, name)).parent
    return service.backend.resolve_checkpoint_files(str(root), name, None)


async def test_a_named_save_is_acknowledged_after_its_commit(mirrored):
    service, mirror = mirrored
    model_id = await created_model(service)
    mirror.gate = asyncio.Event()
    before = time.time()
    request_id = service.submit("tenant", "save_state", _save_state(model_id, 1, "ckpt", ttl_seconds=7200))
    await asyncio.sleep(0.05)
    assert service.retrieve_future("tenant", request_id).state == PENDING, "no ack before the mirror's commit"
    mirror.gate.set()
    future = await await_settled(service, "tenant", request_id)
    assert future.state == DONE and future.result["path"] == f"tinker://{model_id}/weights/ckpt"
    [upload] = mirror.uploads
    local = _committed(service, model_id, "weights", "ckpt")
    assert upload | {"created_at": 0} == {"model_id": model_id, "kind": "weights", "name": "ckpt", "commit_id": local["commit_id"], "files": local["files"], "ttl_seconds": 7200, "created_at": 0}
    assert before <= upload["created_at"] <= time.time()

    named = service.submit("tenant", "save_weights_for_sampler", {"model_id": model_id, "seq_id": 2, "sampler_path": "named", "ttl_seconds": None})
    assert (await await_settled(service, "tenant", named)).state == DONE
    external = service.submit("tenant", "save_weights_external", _external(model_id, 3, "export"))
    assert (await await_settled(service, "tenant", external)).state == DONE
    assert [(u["kind"], u["name"]) for u in mirror.uploads] == [("weights", "ckpt"), ("sampler_weights", "named"), ("external_weights", "export")]


@pytest.mark.parametrize(
    ("op", "kind", "payload"),
    [
        ("save_state", "weights", lambda m: _save_state(m, 1, "ckpt")),
        ("save_weights_for_sampler", "sampler_weights", lambda m: {"model_id": m, "seq_id": 1, "sampler_path": "ckpt", "ttl_seconds": 3600}),
        ("save_weights_external", "external_weights", lambda m: _external(m, 1, "ckpt", ttl_seconds=3600)),
    ],
)
async def test_a_failed_upload_fails_the_save_and_commits_nothing(mirrored, op, kind, payload):
    service, mirror = mirrored
    model_id = await created_model(service)
    mirror.fail = MirrorError("market refused the commit: closed", code="closed")
    future = await await_settled(service, "tenant", service.submit("tenant", op, payload(model_id)))
    assert future.state == FAILED and future.error_category == "server" and "closed" in future.error
    assert _committed(service, model_id, kind, "ckpt") is None, "the local commit is deleted"
    assert service.expiry.entry(f"tinker://{model_id}/{kind}/ckpt") is None
    # the name is free again: a retry after the market recovers succeeds
    mirror.fail = None
    retry = payload(model_id) | {"seq_id": 2}
    assert (await await_settled(service, "tenant", service.submit("tenant", op, retry))).state == DONE
    assert _committed(service, model_id, kind, "ckpt") is not None


async def test_per_step_sampler_saves_are_not_mirrored(mirrored):
    service, mirror = mirrored
    model_id = await created_model(service)
    mirror.fail = MirrorError("down")
    request_id = service.submit("tenant", "save_weights_for_sampler", {"model_id": model_id, "seq_id": 1, "ttl_seconds": None})
    future = await await_settled(service, "tenant", request_id)
    assert future.state == DONE and "sampling_session_id" in future.result
    assert mirror.uploads == []


async def test_external_weights_urls_are_r2_get_urls(mirrored):
    service, mirror = mirrored
    model_id = await created_model(service)
    save = service.submit("tenant", "save_weights_external", _external(model_id, 1, "export"))
    assert (await await_settled(service, "tenant", save)).state == DONE
    local = _committed(service, model_id, "external_weights", "export")

    urls = await service.external_weights_urls("tenant", model_id, "external_weights/export", "http://gateway/")
    assert sorted(urls["urls"]) == ["adapter_config.json", "adapter_model.safetensors"]
    assert all(url.startswith(f"https://bucket/{model_id}/external_weights/export/{local['commit_id']}/") for url in urls["urls"].values())
    assert urls["expires"] and service._downloads == {}, "no local download token is issued"

    # a checkpoint the market does not hold (saved before mirroring) keeps the gateway's own download
    mirror.read_failure = MirrorError("not indexed", code="scope")
    urls = await service.external_weights_urls("tenant", model_id, "external_weights/export", "http://gateway/")
    assert all(url.startswith("http://gateway/api/v1/external_weights/") for url in urls["urls"].values())
    mirror.read_failure = MirrorError("market unreachable")
    with pytest.raises(MirrorError):
        await service.external_weights_urls("tenant", model_id, "external_weights/export", "http://gateway/")


async def test_delete_and_ttl_expiry_delete_in_r2(mirrored, monkeypatch):
    service, mirror = mirrored
    model_id = await created_model(service)
    for seq_id, name, ttl in ((1, "kept", None), (2, "gone", None), (3, "expiring", 3600)):
        save = service.submit("tenant", "save_state", _save_state(model_id, seq_id, name, ttl_seconds=ttl))
        assert (await await_settled(service, "tenant", save)).state == DONE

    await service.delete_checkpoint("tenant", model_id, "weights/gone")
    assert mirror.deletes == [(model_id, "weights", "gone")]
    assert _committed(service, model_id, "weights", "gone") is None

    real_time = time.time
    monkeypatch.setattr(time, "time", lambda: real_time() + 3601)
    await service._expire_checkpoints()
    assert mirror.deletes[-1] == (model_id, "weights", "expiring")
    assert _committed(service, model_id, "weights", "expiring") is None
    assert _committed(service, model_id, "weights", "kept") is not None


async def test_a_failed_r2_delete_keeps_the_checkpoint(mirrored, monkeypatch):
    service, mirror = mirrored
    model_id = await created_model(service)
    save = service.submit("tenant", "save_state", _save_state(model_id, 1, "ckpt", ttl_seconds=3600))
    assert (await await_settled(service, "tenant", save)).state == DONE
    mirror.fail = MirrorError("market unreachable")
    with pytest.raises(MirrorError):
        await service.delete_checkpoint("tenant", model_id, "weights/ckpt")
    assert _committed(service, model_id, "weights", "ckpt") is not None

    real_time = time.time
    monkeypatch.setattr(time, "time", lambda: real_time() + 3601)
    await service._expire_checkpoints()
    assert _committed(service, model_id, "weights", "ckpt") is not None, "kept for the next sweep"
    assert service.expiry.entry(f"tinker://{model_id}/weights/ckpt") is not None
    mirror.fail = None
    await service._expire_checkpoints()
    assert _committed(service, model_id, "weights", "ckpt") is None


async def test_without_a_mirror_downloads_stay_local(tmp_path):
    service = TinkerService(FakeBackend(), make_config(tmp_path))
    run_task = asyncio.create_task(service.run())
    try:
        model_id = await created_model(service)
        save = service.submit("tenant", "save_weights_external", _external(model_id, 1, "export"))
        assert (await await_settled(service, "tenant", save)).state == DONE
        urls = await service.external_weights_urls("tenant", model_id, "external_weights/export", "http://gw/")
        assert all(url.startswith("http://gw/api/v1/external_weights/") for url in urls["urls"].values())
        with pytest.raises(NotFoundError):
            await service.download_path("forged", "adapter_config.json")
    finally:
        run_task.cancel()
        with suppress(asyncio.CancelledError):
            await run_task


async def test_an_overwrite_whose_mirror_fails_keeps_the_previous_commit(mirrored):
    service, mirror = mirrored
    model_id = await created_model(service)
    first = service.submit("tenant", "save_state", _save_state(model_id, 1, "ckpt", ttl_seconds=7200))
    assert (await await_settled(service, "tenant", first)).state == DONE
    previous = _committed(service, model_id, "weights", "ckpt")
    expiry = service.expiry.entry(f"tinker://{model_id}/weights/ckpt")

    mirror.fail = MirrorError("market refused the commit: closed", code="closed")
    again = service.submit("tenant", "save_state", _save_state(model_id, 2, "ckpt", overwrite=True))
    assert (await await_settled(service, "tenant", again)).state == FAILED
    await asyncio.gather(*service._cleanup_tasks)
    assert _committed(service, model_id, "weights", "ckpt") == previous, "the acknowledged commit is live again"
    assert service.expiry.entry(f"tinker://{model_id}/weights/ckpt") == expiry
    root = Path(previous["path"]).parent
    assert sorted(p.name for p in root.iterdir()) == sorted(["ckpt", Path(previous["path"]).name]), "the failed commit is gone"

    load = service.submit("tenant", "load_state", {"model_id": model_id, "seq_id": 3, "path": f"tinker://{model_id}/weights/ckpt", "optimizer": True})
    assert (await await_settled(service, "tenant", load)).state == DONE
    assert service.backend.named("load_slot")[-1]["source"]["path"] == previous["path"]


async def test_a_name_the_bucket_cannot_hold_is_a_user_error(mirrored):
    service, mirror = mirrored
    model_id = await created_model(service)
    mirror.fail = UserInputError("'a..b' cannot be mirrored")
    future = await await_settled(service, "tenant", service.submit("tenant", "save_state", _save_state(model_id, 1, "a..b")))
    assert future.state == FAILED and future.error_category == "user"
    assert _committed(service, model_id, "weights", "a..b") is None


@pytest.mark.parametrize("refusal", [UserInputError("'a..b' cannot be mirrored"), MirrorError("not indexed", code="scope"), MirrorError("gone", code="missing")])
async def test_a_checkpoint_the_market_never_held_is_still_deleted_here(mirrored, monkeypatch, refusal):
    service, mirror = mirrored
    model_id = await created_model(service)
    for seq_id, name, ttl in ((1, "by-hand", None), (2, "expiring", 3600)):
        save = service.submit("tenant", "save_state", _save_state(model_id, seq_id, name, ttl_seconds=ttl))
        assert (await await_settled(service, "tenant", save)).state == DONE
    mirror.fail = refusal
    await service.delete_checkpoint("tenant", model_id, "weights/by-hand")
    assert _committed(service, model_id, "weights", "by-hand") is None
    real_time = time.time
    monkeypatch.setattr(time, "time", lambda: real_time() + 3601)
    await service._expire_checkpoints()
    assert _committed(service, model_id, "weights", "expiring") is None
