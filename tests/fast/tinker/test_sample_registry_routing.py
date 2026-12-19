"""Tinker mode on a routing base: the registry keeps each sample's routing text; a datum gets its samples' rows."""

import asyncio
import hashlib
import json
import logging
from contextlib import suppress

import httpx
import numpy as np
import pytest
from tests.fast.tinker.harness import FakeBackend, await_settled, created_model, fb_payload, make_config

from miles.tinker.core.sample_registry import SampleRegistry
from miles.tinker.core.service import TinkerService
from miles.tinker.market_sampler import MarketBackend
from miles.tinker.routing import DatumRouting, PendingRouting, RoutingShape, encode_routing
from miles.tinker.runtime import _build_train_data
from miles.utils.replay_base import NATURAL

SHAPE = RoutingShape(layers=2, top_k=2, experts=8)
SECRET = b"s" * 32


def _routing(rows: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([[np.sort(rng.choice(8, 2, replace=False)) for _ in range(2)] for _ in range(rows)],
                    dtype=np.uint8)


def test_registry_keeps_the_transport_text_until_expiry():
    now = [0.0]
    registry = SampleRegistry(ttl_s=10.0, clock=lambda: now[0])
    text = encode_routing(_routing(4, 1).tobytes())
    registry.register("t", "s1", [1, 2], [3, 4, 5], [9, 9, 9], routing=text, routing_sha256="ab" * 32)
    assert registry.routing_text("s1") == text
    assert registry._samples["s1"].routing_sha256 == "ab" * 32
    now[0] = 11.0
    registry.register("t", "s2", [7], [8], [9])
    assert registry.routing_text("s1") is None and registry.routing_text("s2") is None


def test_bad_routing_is_dropped_not_fatal(caplog):
    registry = SampleRegistry()
    registry.register("t", "bad", [1, 2], [3, 4], [9, 9], routing="not base64!")
    registry.register("t", "short", [1, 2, 3, 4, 10], [11], [9],
                      routing=encode_routing(_routing(2, 2).tobytes()))
    routing = DatumRouting(SHAPE)
    tokens = [1, 2, 3, 4, 10, 11]
    with caplog.at_level(logging.WARNING, logger="miles.tinker.routing"):
        for _ in range(2):
            rows = routing.for_datum(registry, registry.match("t", tokens), len(tokens) - 1)
            assert rows.shape == (5, 2, 2) and (rows == NATURAL).all()
    warned = [r.getMessage() for r in caplog.records]
    assert len(warned) == 2 and any("bad" in w for w in warned) and any("short" in w for w in warned)
    assert registry.routing_text("bad") is None and registry.routing_text("short") is None
    assert len(registry.match("t", tokens)) == 2, "the samples stay registered"


class Market:
    """One miner answers every job; on an upload job each sequence carries its routing."""

    def __init__(self):
        self.jobs = {}
        self.routings = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST" and path == "/tinker/jobs":
            job = json.loads(request.content)
            self.jobs[job["job_id"]] = job
            return httpx.Response(200, json={"ok": True})
        if request.method == "GET" and path.endswith("/result"):
            job = self.jobs[path.split("/")[3]]
            seqs = []
            for i in range(job["num_samples"]):
                seq = {"tokens": [7, 8, 2 + i], "logprobs": [-0.1] * 3, "stop_reason": "stop"}
                if job.get("routing") == "upload":
                    blob = _routing(len(job["prompt_tokens"]) + 3 - 1, 10 + i)
                    self.routings.append(blob)
                    seq |= {"routing_sha256": hashlib.sha256(blob.tobytes()).hexdigest(),
                            "routing": encode_routing(blob.tobytes())}
                seqs.append(seq)
            return httpx.Response(200, json={"state": "done", "miner": "5Miner", "sequences": seqs})
        return httpx.Response(404)


def _keys(nonce, index, length):
    return [index + 1] * length


def _backend(market, **kw):
    return MarketBackend(FakeBackend(), market_url="http://market", token="tok", secret=SECRET,
                         public_url="https://gw.example", draw_keys=_keys,
                         http=httpx.AsyncClient(transport=httpx.MockTransport(market)), **kw)


def _payload():
    return {"num_samples": 2, "prompt_tokens": [1, 2],
            "sampling_params": {"max_tokens": 3, "temperature": 1.0, "top_p": 1.0, "top_k": -1, "seed": None,
                                "stop": []},
            "prompt_logprobs": False, "topk_prompt_logprobs": 0}


@pytest.mark.parametrize("routing", [False, True])
async def test_upload_mode_only_on_routing_base(routing):
    market = Market()
    result = await _backend(market, routing=routing).sample(_payload(), None, None)
    [job] = market.jobs.values()
    if routing:
        assert job["routing"] == "upload"
        assert all(s["routing"] and len(s["routing_sha256"]) == 64 for s in result["sequences"])
    else:
        assert "routing" not in job
        assert all("routing" not in s for s in result["sequences"])


@pytest.fixture
async def gateway(tmp_path):
    market = Market()
    service = TinkerService(_backend(market, routing=True), make_config(tmp_path, verify_samples=True),
                            routing=DatumRouting(SHAPE))
    task = asyncio.create_task(service.run())
    try:
        yield service, market
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def _datum(tokens, loss_fn="cross_entropy"):
    n = len(tokens) - 1
    datum = {"tokens": tokens, "target_tokens": tokens[1:], "target_len": n}
    if loss_fn == "cross_entropy":
        return datum | {"weights": [1.0] * n}
    return datum | {"sampling_logprobs": [0.0] * n, "advantages": [1.0] * n}


@pytest.mark.parametrize("loss_fn, op", [("importance_sampling", "forward_backward"),
                                         ("cross_entropy", "forward_only")])
async def test_datums_carry_their_samples_routing(gateway, loss_fn, op):
    service, market = gateway
    request_id, _ = service.submit_sample("tenant", _payload())
    future = await await_settled(service, "tenant", request_id)
    assert all("routing" not in s and "routing_sha256" not in s for s in future.result["sequences"])

    model_id = await created_model(service)
    with_sample, without = [1, 2, 7, 8, 3, 50], [60, 61, 62]
    rid = service.submit("tenant", op, fb_payload(model_id, 1, [_datum(with_sample, loss_fn), _datum(without, loss_fn)], loss_fn))
    settled = await await_settled(service, "tenant", rid)
    assert settled.error is None, settled.error
    sent = service.backend.named(op)[0]["slot_datums"]
    assert all(isinstance(d["rollout_routed_experts"], PendingRouting) for _, d in sent), "decoded at dispatch"
    train_data = _build_train_data(sent)
    first, second = train_data["rollout_routed_experts"]
    assert first.shape == (5, 2, 2) and first.dtype == np.int32
    assert np.array_equal(first[:4], market.routings[1]) and (first[4:] == NATURAL).all()
    assert second.shape == (2, 2, 2) and (second == NATURAL).all()


async def test_a_queued_datum_holds_no_decoded_routing(tmp_path):
    market = Market()
    service = TinkerService(_backend(market, routing=True), make_config(tmp_path, verify_samples=True),
                            routing=DatumRouting(SHAPE))
    task = asyncio.create_task(service.run())
    try:
        request_id, _ = service.submit_sample("tenant", _payload())
        await await_settled(service, "tenant", request_id)
        model_id = await created_model(service)
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
    payload = fb_payload(model_id, 1, [_datum([1, 2, 7, 8, 3, 50])])
    service.submit("tenant", "forward_backward", payload)  # queued: the dispatcher is stopped
    assert not service.backend.named("forward_backward")
    [datum] = payload["datums"]
    pending = datum["rollout_routed_experts"]
    assert isinstance(pending, PendingRouting) and not isinstance(pending, np.ndarray)
    assert all(isinstance(text, str) for *_, text in pending.samples)
    assert [(start, rows) for start, rows, *_ in pending.samples] == [(0, 4)]
    assert np.array_equal(pending.build()[:4], market.routings[1])


async def test_plain_base_datums_carry_no_routing(tmp_path):
    market = Market()
    service = TinkerService(_backend(market), make_config(tmp_path, verify_samples=True))
    task = asyncio.create_task(service.run())
    try:
        model_id = await created_model(service)
        rid = service.submit("tenant", "forward_backward", fb_payload(model_id, 1, [_datum([1, 2, 3])]))
        settled = await await_settled(service, "tenant", rid)
        assert settled.error is None, settled.error
        assert "rollout_routed_experts" not in service.backend.named("forward_backward")[0]["slot_datums"][0][1]
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


class PlainMarket(Market):
    """A market serving a plain base: it ignores the job's routing mode."""

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/tinker/jobs":
            job = json.loads(request.content)
            job.pop("routing", None)
            self.jobs[job["job_id"]] = job
            return httpx.Response(200, json={"ok": True})
        return super().__call__(request)


async def test_missing_routing_on_a_routing_base_warns_once_per_sampler(caplog):
    backend = _backend(PlainMarket(), routing=True)
    with caplog.at_level(logging.WARNING, logger="miles.tinker.market_sampler"):
        for _ in range(2):
            result = await backend.sample(_payload(), None, None)
            assert all(s["routing"] is None for s in result["sequences"])
    assert len([r for r in caplog.records if "without routing" in r.getMessage()]) == 1
