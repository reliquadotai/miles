"""Reliquary Tinker mode: sample() through the miner market, the samples registered and marked for verification."""

import asyncio
import hashlib
import io
import json
import tarfile
from collections import deque
from contextlib import suppress

import httpx
import pytest
from tests.fast.tinker.harness import FakeBackend, await_settled, created_model, fb_payload, make_config

from miles.tinker.core.service import TinkerService
from miles.tinker.core.types import UserInputError
from miles.tinker.market_sampler import MarketBackend, drain, job_nonce, pack_adapter

SECRET = b"s" * 32


class Market:
    """The market's HTTP surface: one miner answers every job at once."""

    def __init__(self, fail=None):
        self.jobs, self.verdicts, self.fail = {}, [], fail

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer tok"
        path = request.url.path
        if request.method == "POST" and path == "/tinker/jobs":
            job = json.loads(request.content)
            self.jobs[job["job_id"]] = job
            return httpx.Response(200, json={"ok": True})
        if request.method == "GET" and path.endswith("/result"):
            job = self.jobs[path.split("/")[3]]
            if self.fail:
                return httpx.Response(200, json={"state": "failed", "error": self.fail})
            seqs = [{"tokens": [7, 8, 2 + i], "logprobs": [-0.1] * 3, "stop_reason": "stop"}
                    for i in range(job["num_samples"])]
            return httpx.Response(200, json={"state": "done", "miner": "5Miner", "sequences": seqs})
        if request.method == "POST" and path == "/tinker/verdicts":
            self.verdicts.extend(json.loads(request.content)["verdicts"])
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)


def _keys(nonce, index, length):
    return [hash((nonce, index, t)) & (2**62 - 1) for t in range(length)]


def _market_backend(market, **kw):
    return MarketBackend(FakeBackend(), market_url="http://market", token="tok", secret=SECRET,
                         public_url="https://gw.example", draw_keys=_keys,
                         http=httpx.AsyncClient(transport=httpx.MockTransport(market)), **kw)


@pytest.fixture
async def gateway(tmp_path):
    market = Market()
    service = TinkerService(_market_backend(market), make_config(tmp_path, verify_samples=True))
    task = asyncio.create_task(service.run())
    try:
        yield service, market
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def _payload(**params):
    return {"num_samples": 2, "prompt_tokens": [1, 2],
            "sampling_params": {"max_tokens": 3, "temperature": 1.0, "top_p": 1.0, "top_k": -1, "seed": None,
                                "stop": [2, 3, 4]} | params,
            "prompt_logprobs": False, "topk_prompt_logprobs": 0}


async def test_sampled_by_the_market_then_verified_in_training(gateway):
    service, market = gateway
    request_id, ids = service.submit_sample("tenant", _payload())
    future = await await_settled(service, "tenant", request_id)
    sequences = future.result["sequences"]
    assert [s["tokens"] for s in sequences] == [[7, 8, 2], [7, 8, 3]]
    assert all("draw_keys" not in s and "draw_meta" not in s for s in sequences), "kept inside the gateway"
    [job] = market.jobs.values()
    assert job["nonce"] == job_nonce(SECRET, job["job_id"]) and job["stop"] == [2, 3, 4]

    model_id = await created_model(service)
    tokens = [1, 2, 7, 8, 3]
    datum = {"tokens": tokens, "target_tokens": tokens[1:], "target_len": 4, "sampling_logprobs": [0.0] * 4,
             "advantages": [1.0] * 4}
    rid = service.submit("tenant", "forward_backward", fb_payload(model_id, 1, [datum], "importance_sampling"))
    await await_settled(service, "tenant", rid)
    sent = service.backend.named("forward_backward")[0]["slot_datums"][0][1]
    assert sent["draw_mask"] == [0, 1, 1, 1]
    assert sent["draw_keys"][1:] == _keys(job["nonce"], 1, 3), "the gateway's own keys, rollout 1"
    assert service.samples.match("tenant", tokens)[0].meta == {"miner": "5Miner", "job_id": job["job_id"], "index": 1}


async def test_a_failed_job_fails_the_sample(tmp_path):
    service = TinkerService(_market_backend(Market(fail="no miner completed the job")),
                            make_config(tmp_path, verify_samples=True))
    task = asyncio.create_task(service.run())
    try:
        request_id, _ = service.submit_sample("tenant", _payload())
        future = await await_settled(service, "tenant", request_id)
        assert future.error_category == "server" and "no miner" in future.error
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


@pytest.mark.parametrize("payload, match", [
    (dict(_payload(), prompt_logprobs=True), "prompt logprobs"),
    (_payload(stop=["</s>"]), "token ids"),
    (_payload(temperature=0.0), "positive temperature"),
])
async def test_requests_the_market_cannot_serve(payload, match):
    backend = _market_backend(Market())
    with pytest.raises(UserInputError, match=match):
        await backend.sample(payload, None, None)


def test_adapters_pack_deterministically(tmp_path):
    (tmp_path / "adapter_config.json").write_text("{}")
    (tmp_path / "adapter_model.safetensors").write_bytes(b"w")
    first = pack_adapter(str(tmp_path))
    (tmp_path / "adapter_config.json").touch()
    assert pack_adapter(str(tmp_path)) == first, "mtimes do not change the export's hash"
    with tarfile.open(fileobj=io.BytesIO(first)) as tar:
        assert tar.getnames() == ["adapter_config.json", "adapter_model.safetensors"]
    backend = _market_backend(Market())
    ref = backend._adapter(str(tmp_path))
    assert ref["sha256"] == hashlib.sha256(first).hexdigest()
    assert ref["url"] == f"https://gw.example/market/adapters/{ref['sha256']}"


async def test_verdicts_are_forwarded_and_kept_on_failure():
    market = Market()
    backend = _market_backend(market)
    queue = deque([{"sample_id": "s1", "paid": True}])
    ticks = []

    async def sleep(_):
        ticks.append(1)
        if len(ticks) > 2:
            raise asyncio.CancelledError

    with suppress(asyncio.CancelledError):
        await backend.forward_verdicts(drain(queue), sleep=sleep)
    assert market.verdicts == [{"sample_id": "s1", "paid": True}] and not queue


class FlakyMarket(Market):
    """Drops the first replies of each kind: a read timeout, then a proxy 502."""

    def __init__(self):
        super().__init__()
        self.drops = {"POST": [httpx.ReadTimeout(""), httpx.Response(502, text="<html>bad gateway</html>")],
                      "GET": [httpx.ReadTimeout(""), httpx.Response(504, text="<html>timeout</html>")]}
        self.posts = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/tinker/jobs":
            self.posts += 1
        drops = self.drops.get(request.method)
        if drops and request.url.path != "/tinker/verdicts":
            drop = drops.pop(0)
            if isinstance(drop, Exception):
                raise drop
            return drop
        return super().__call__(request)


async def test_transient_market_errors_are_retried():
    market, sleeps = FlakyMarket(), []

    async def sleep(seconds):
        sleeps.append(seconds)

    backend = _market_backend(market, sleep=sleep)
    out = await backend.sample(_payload(), None, None)
    assert len(out["sequences"]) == 2, out
    assert market.posts == 3 and len(market.jobs) == 1, "the same job resent, never a second one"
    assert sleeps == [1.0, 2.0, 1.0, 2.0]


async def test_an_unreachable_market_fails_the_sample_at_the_deadline():
    clock = [0.0]

    async def sleep(seconds):
        clock[0] += seconds

    def down(request):
        raise httpx.ConnectError("refused")

    backend = _market_backend(down, sleep=sleep, now=lambda: clock[0], sample_timeout_s=60)
    out = await backend.sample(_payload(), None, None)
    assert out["error"].startswith("market unreachable: ConnectError refused")
    assert 60 <= clock[0] < 80


async def test_an_image_sample_reaches_the_miners_with_its_images_and_pays_only_a_datum_with_them(gateway):
    service, market = gateway
    payload = _payload() | {"prompt_tokens": [1, 9, 9, 2], "images": ["data:image/png;base64,AA"],
                            "image_sha256": ["a" * 64]}
    request_id, _ = service.submit_sample("tenant", payload)
    await await_settled(service, "tenant", request_id)
    [job] = market.jobs.values()
    assert job["images"] == ["data:image/png;base64,AA"]

    model_id = await created_model(service)
    tokens = [1, 9, 9, 2, 7, 8, 3]

    def datum(digests):
        return {"tokens": tokens, "target_tokens": tokens[1:], "target_len": 6, "sampling_logprobs": [0.0] * 6,
                "advantages": [1.0] * 6, "image_sha256": digests, "vision": {}}

    for seq_id, digests, paid in ((1, ["a" * 64], [0, 0, 0, 1, 1, 1]), (2, ["b" * 64], [0] * 6)):
        rid = service.submit("tenant", "forward_backward",
                             fb_payload(model_id, seq_id, [datum(digests)], "importance_sampling"))
        await await_settled(service, "tenant", rid)
        sent = service.backend.named("forward_backward")[-1]["slot_datums"][0][1]
        assert sent["draw_mask"] == paid, digests


async def test_a_text_sample_sends_no_images():
    market = Market()
    await _market_backend(market).sample(_payload(), None, None)
    assert all("images" not in job for job in market.jobs.values())


@pytest.mark.parametrize("max_tokens, waited", [(3, 60), (32_000, 60 + 4000)])
async def test_the_deadline_leaves_a_miner_the_time_its_length_needs(max_tokens, waited):
    clock, deleted = [0.0], []

    def slow(request):
        if request.method == "GET":
            clock[0] += 20.0
            return httpx.Response(200, json={"state": "leased"})
        if request.method == "DELETE":
            deleted.append(request.url.path)
        return httpx.Response(200, json={"ok": True})

    backend = _market_backend(slow, now=lambda: clock[0], sample_timeout_s=60)
    out = await backend.sample(_payload(max_tokens=max_tokens), None, None)
    assert out == {"error": "no miner answered in time"} and len(deleted) == 1
    assert waited <= clock[0] <= waited + 40
