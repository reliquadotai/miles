"""The checkpoint mirror: a named save's files go to the market's bucket through presigned URLs, then are committed."""

import hashlib
import json

import httpx
import pytest

from miles.tinker.core.types import MirrorError, UserInputError
from miles.tinker.mirror import CheckpointMirror, bucket_segment, task_id_from_market_url

PREFIX = "reliquary/tinker-checkpoints/task-1"


class Market:
    """The market's checkpoint routes and the bucket behind its presigned URLs."""

    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.calls: list[tuple[str, dict]] = []
        self.refuse: dict[str, tuple[int, dict]] = {}
        self.put_failures = 0
        self.put_headers: list[httpx.Headers] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "bucket":
            assert request.method == "PUT" and "authorization" not in request.headers
            self.put_headers.append(request.headers)
            if self.put_failures:
                self.put_failures -= 1
                return httpx.Response(500)
            self.objects[request.url.path.lstrip("/")] = request.read()
            return httpx.Response(200)
        assert request.headers["authorization"] == "Bearer tok"
        route = request.url.path.removeprefix("/rl/task-1/trainer/tinker/checkpoints/")
        body = json.loads(request.content)
        self.calls.append((route, body))
        if route in self.refuse:
            status, reply = self.refuse[route]
            return httpx.Response(status, json=reply)
        if route == "uploads":
            return httpx.Response(200, json={"urls": {k: f"https://bucket/{k}?sig=put" for k in body["keys"]}})
        if route == "reads":
            return httpx.Response(200, json={"urls": {k: f"https://bucket/{k}?sig=get" for k in body["keys"]}})
        if route == "commit":
            return httpx.Response(200, json={"ok": True, "entry": body})
        if route == "delete":
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    def routes(self) -> list[str]:
        return [route for route, _ in self.calls]


class Clock:
    """Time that only passes in ``sleep``."""

    def __init__(self):
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    async def sleep(self, seconds: float) -> None:
        self.t += seconds


def _mirror(market: Market, **kw) -> CheckpointMirror:
    clock = Clock()
    kw = {"now": clock, "sleep": clock.sleep} | kw
    return CheckpointMirror("http://market/rl/task-1/trainer", "tok", task_id="task-1", http=httpx.AsyncClient(transport=httpx.MockTransport(market)), **kw)


def _checkpoint(tmp_path):
    (tmp_path / "adapter_state").mkdir()
    files = {"adapter_config.json": b'{"r": 8}', "adapter_model.safetensors": b"w" * 1000, "adapter_state/.metadata": b"meta", "adapter_state/__0_0.distcp": b"state"}
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    return files


async def test_an_upload_puts_every_file_then_commits_their_hashes(tmp_path):
    market = Market()
    files = _checkpoint(tmp_path)
    entry = await _mirror(market).upload("model-1", "weights", "ckpt", "c0ffee", str(tmp_path), sorted(files), ttl_seconds=7200, created_at=1234.5)

    assert market.routes() == ["uploads", "commit"]
    flat = {"adapter_config.json": "adapter_config.json", "adapter_model.safetensors": "adapter_model.safetensors", "adapter_state/.metadata": "adapter_state--.metadata", "adapter_state/__0_0.distcp": "adapter_state--__0_0.distcp"}
    keys = [f"{PREFIX}/model-1/weights/ckpt/c0ffee/{flat[f]}" for f in sorted(files)]
    assert market.calls[0][1] == {"keys": keys, "sizes": [len(files[f]) for f in sorted(files)]}
    assert market.objects == {key: files[f] for key, f in zip(keys, sorted(files), strict=False)}
    # presigned PUTs take a length, never a chunked body
    assert all("transfer-encoding" not in h and "content-length" in h for h in market.put_headers)
    commit = market.calls[1][1]
    assert commit == {"model_id": "model-1", "kind": "weights", "name": "ckpt", "commit_id": "c0ffee", "created_at": 1234.5, "ttl_seconds": 7200, "files": [{"name": flat[f], "size": len(files[f]), "sha256": hashlib.sha256(files[f]).hexdigest()} for f in sorted(files)]}
    assert entry == commit


async def test_a_failed_put_is_retried_once_then_succeeds(tmp_path):
    market = Market()
    market.put_failures = 1
    files = _checkpoint(tmp_path)
    await _mirror(market).upload("m", "weights", "ckpt", "c1", str(tmp_path), sorted(files), ttl_seconds=None, created_at=1.0)
    assert len(market.objects) == len(files) and market.routes() == ["uploads", "commit"]


async def test_a_put_that_keeps_failing_commits_nothing(tmp_path):
    market = Market()
    market.put_failures = 100
    files = _checkpoint(tmp_path)
    with pytest.raises(MirrorError, match="upload"):
        await _mirror(market).upload("m", "weights", "ckpt", "c1", str(tmp_path), sorted(files), ttl_seconds=None, created_at=1.0)
    assert market.routes() == ["uploads"], "no commit after a failed upload"


@pytest.mark.parametrize(("route", "status", "code"), [("uploads", 409, "closed"), ("uploads", 413, "size"), ("commit", 409, "limit"), ("uploads", 503, None)])
async def test_a_market_refusal_fails_the_upload_with_its_code(tmp_path, route, status, code):
    market = Market()
    market.refuse[route] = (status, {"error": code} if code else {"error": "checkpoints not available"})
    files = _checkpoint(tmp_path)
    with pytest.raises(MirrorError) as raised:
        await _mirror(market).upload("m", "weights", "ckpt", "c1", str(tmp_path), sorted(files), ttl_seconds=None, created_at=1.0)
    assert raised.value.code == code


@pytest.mark.parametrize("route", ["uploads", "commit"])
async def test_a_market_restart_delays_a_save_and_does_not_fail_it(tmp_path, route):
    market, clock = Market(), Clock()
    market.refuse[route] = (503, {"error": "task_down"})

    async def sleep(seconds: float) -> None:
        clock.t += seconds
        if clock.t > 90:
            market.refuse.clear()

    files = _checkpoint(tmp_path)
    await _mirror(market, now=clock, sleep=sleep).upload("m", "weights", "ckpt", "c1", str(tmp_path), sorted(files), ttl_seconds=None, created_at=1.0)
    assert len(market.objects) == len(files) and market.routes()[-1] == "commit" and 90 < clock.t < 120


async def test_a_refusal_is_not_retried(tmp_path):
    market = Market()
    market.refuse["uploads"] = (409, {"error": "closed"})
    files = _checkpoint(tmp_path)
    with pytest.raises(MirrorError):
        await _mirror(market).upload("m", "weights", "ckpt", "c1", str(tmp_path), sorted(files), ttl_seconds=None, created_at=1.0)
    assert market.routes() == ["uploads"]


async def test_an_unreachable_market_fails_the_upload(tmp_path):
    def down(request):
        raise httpx.ConnectError("refused")

    mirror = CheckpointMirror("http://market/rl/task-1/trainer", "tok", task_id="task-1", http=httpx.AsyncClient(transport=httpx.MockTransport(down)), now=(clock := Clock()), sleep=clock.sleep)
    with pytest.raises(MirrorError, match="unreachable"):
        await mirror.upload("m", "weights", "ckpt", "c1", str(tmp_path), [], ttl_seconds=None, created_at=1.0)


async def test_session_model_ids_map_to_bucket_segments_and_ambiguous_names_are_refused(tmp_path):
    market = Market()
    (tmp_path / "a.json").write_bytes(b"{}")
    await _mirror(market).upload("session-ab:train:0", "weights", "ck:1", "c1", str(tmp_path), ["a.json"], ttl_seconds=None, created_at=1.0)
    assert market.calls[0][1]["keys"] == [f"{PREFIX}/session-ab..train..0/weights/ck..1/c1/a.json"]
    assert market.calls[1][1]["model_id"] == "session-ab..train..0" and market.calls[1][1]["name"] == "ck..1"
    with pytest.raises(UserInputError, match="cannot be mirrored"):
        await _mirror(market).upload("m", "weights", "a..b", "c1", str(tmp_path), ["a.json"], ttl_seconds=None, created_at=1.0)


async def test_checkpoint_urls_are_presigned_gets_by_local_file_name():
    market = Market()
    urls = await _mirror(market).checkpoint_urls("model-1", "external_weights", "export", "c9", ["adapter_config.json", "adapter_model.safetensors"])
    key = f"{PREFIX}/model-1/external_weights/export/c9"
    assert market.calls == [("reads", {"keys": [f"{key}/adapter_config.json", f"{key}/adapter_model.safetensors"]})]
    assert urls == {"adapter_config.json": f"https://bucket/{key}/adapter_config.json?sig=get", "adapter_model.safetensors": f"https://bucket/{key}/adapter_model.safetensors?sig=get"}


async def test_read_urls_of_an_unindexed_checkpoint_name_the_refusal():
    market = Market()
    market.refuse["reads"] = (403, {"error": "scope"})
    with pytest.raises(MirrorError) as raised:
        await _mirror(market).read_urls([f"{PREFIX}/m/external_weights/x/c/a.json"])
    assert raised.value.code == "scope"


async def test_a_delete_names_the_checkpoint():
    market = Market()
    await _mirror(market).delete("session-ab:train:0", "weights", "ckpt")
    assert market.calls == [("delete", {"model_id": "session-ab..train..0", "kind": "weights", "name": "ckpt"})]
    market.refuse["delete"] = (409, {"error": "conflict"})
    with pytest.raises(MirrorError):
        await _mirror(market).delete("m", "weights", "ckpt")


def test_the_task_id_is_read_from_the_market_url():
    assert task_id_from_market_url("https://front.example/rl/task-1/trainer") == "task-1"
    assert task_id_from_market_url("https://front.example/rl/task-1/trainer/") == "task-1"
    assert task_id_from_market_url("http://market") is None


@pytest.mark.parametrize(("sep", "mark", "pattern"), [(":", ".", r"[A-Za-z0-9._-]{1,128}"), ("/", "-", r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")])
def test_the_segment_mapping_is_injective(sep, mark, pattern):
    import itertools
    import re

    alphabet = ["x", ".", "-", sep]
    values = ["a" + "".join(p) + "b" for n in (1, 2, 3) for p in itertools.product(alphabet, repeat=n)]
    values += ["a.:b", "a:.b", "x./y", "x/.y"]
    mapped = {}
    for value in values:
        try:
            out = bucket_segment(value, sep, re.compile(pattern), mark)
        except UserInputError:
            continue
        assert out not in mapped, f"{value!r} and {mapped[out]!r} both map to {out!r}"
        mapped[out] = value
    for ambiguous in (f"a{mark}{sep}b", f"a{sep}{mark}b", f"a{mark}{mark}b"):
        with pytest.raises(UserInputError):
            bucket_segment(ambiguous, sep, re.compile(pattern), mark)
    if sep == ":":
        assert "a.:b" not in mapped.values() and "a:.b" not in mapped.values()
    else:
        assert mapped["x.--y"] == "x./y" and mapped["x--.y"] == "x/.y", "the DCP layout's '/.' stays mirrorable"


async def test_a_failed_put_cancels_its_siblings(tmp_path):
    import asyncio

    started, cancelled = [], []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host != "bucket":
            body = json.loads(request.content)
            return httpx.Response(200, json={"urls": {k: f"https://bucket/{k}" for k in body["keys"]}})
        name = request.url.path.rsplit("/", 1)[1]
        started.append(name)
        if name == "bad.json":
            return httpx.Response(403)
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.append(name)
            raise
        return httpx.Response(200)

    for name in ("bad.json", "slow.json"):
        (tmp_path / name).write_bytes(b"x")
    mirror = CheckpointMirror("http://market/rl/task-1/trainer", "tok", task_id="task-1", http=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    with pytest.raises(MirrorError, match="bad.json"):
        await asyncio.wait_for(mirror.upload("m", "weights", "ck", "c1", str(tmp_path), ["bad.json", "slow.json"], ttl_seconds=None, created_at=1.0), 5)
    assert cancelled == ["slow.json"]
