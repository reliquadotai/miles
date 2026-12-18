"""Routing base: after each forward_backward the gateway posts, once per matched sample, the routing statistic the
market's group rule reads (``/tinker/routing-stats``), off the batch path."""

import asyncio
import collections
import hashlib
import json
import logging
from contextlib import suppress

import httpx
import numpy as np
import pytest
from tests.fast.tinker.harness import FakeBackend, await_settled, created_model, fb_payload, make_config

from miles.tinker.core.service import TinkerService
from miles.tinker.market_sampler import MarketBackend, drain
from miles.tinker.routing import DatumRouting, RoutingShape, encode_routing
from miles.tinker.runtime import _build_train_data

SHAPE = RoutingShape(layers=40, top_k=2, experts=8)
SECRET = b"s" * 32
# sample A: prompt [1, 2] + [3, 4] (rows 0..2, completion rows 1..2); sample B: prompt [1..5] + [6, 7] (rows 0..5,
# 0..2 taken by A, completion rows 4..5)
TOKENS = [1, 2, 3, 4, 5, 6, 7]
ROUTING_OVER = [0, 2, 1, 0, 0, 3]


def _routing(rows: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.sort(rng.random((rows, SHAPE.layers, SHAPE.experts)).argsort(-1)[..., : SHAPE.top_k], -1).astype(
        np.uint8)


class StatsBackend(FakeBackend):
    """Builds the train data as the runtime does and returns ``routing_over`` per datum as the trainer does."""

    def __init__(self, routing_over=ROUTING_OVER):
        super().__init__()
        self.routing_over = routing_over

    async def forward_backward(self, batch_id, slot_datums, loss_fn, loss_fn_config):
        outputs = await super().forward_backward(batch_id, slot_datums, loss_fn, loss_fn_config)
        if "rollout_routed_experts" in slot_datums[0][1]:
            _build_train_data(slot_datums)
        return [o | {"routing_over": list(self.routing_over)} for o in outputs]

    async def forward_only(self, batch_id, slot_datums, loss_fn, loss_fn_config):
        outputs = await super().forward_only(batch_id, slot_datums, loss_fn, loss_fn_config)
        _build_train_data(slot_datums)
        return [o | {"routing_over": list(self.routing_over)} for o in outputs]


def _register(service, routing=True):
    for sample_id, job_id, prompt, completion in (("A", "jobA", [1, 2], [3, 4]), ("B", "jobB", [1, 2, 3, 4, 5], [6, 7])):
        kw = {}
        if routing:
            blob = _routing(len(prompt) + len(completion) - 1, len(prompt))
            kw = {"routing": encode_routing(blob.tobytes()), "routing_sha256": hashlib.sha256(blob.tobytes()).hexdigest()}
        service.samples.register("tenant", sample_id, prompt, completion, [1] * len(completion),
                                 {"miner": "5Miner", "job_id": job_id, "index": 0}, **kw)


def _datum():
    n = len(TOKENS) - 1
    return {"tokens": TOKENS, "target_tokens": TOKENS[1:], "target_len": n, "weights": [1.0] * n}


@pytest.fixture
async def run_service(tmp_path):
    tasks = []

    def start(routing=True):
        service = TinkerService(StatsBackend(), make_config(tmp_path, verify_samples=True),
                                routing=DatumRouting(SHAPE) if routing else None)
        tasks.append(asyncio.create_task(service.run()))
        return service

    yield start
    for task in tasks:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


async def _train(service, seq_id=1):
    model_id = await created_model(service) if seq_id == 1 else next(iter(service.models))
    rid = service.submit("tenant", "forward_backward", fb_payload(model_id, seq_id, [_datum()]))
    settled = await await_settled(service, "tenant", rid)
    assert settled.error is None, settled.error
    assert all("routing_over" not in o for o in settled.result["outputs"]), "never in the client's result"
    return settled


class Market:
    def __init__(self, replies=None):
        self.posts, self.replies = [], list(replies or [])

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer tok"
        assert request.url.path == "/rl/trainer/tinker/routing-stats"
        self.posts.append(json.loads(request.content))
        reply = self.replies.pop(0) if self.replies else httpx.Response(200, json={"ok": True})
        if isinstance(reply, Exception):
            raise reply
        return reply


def _market_backend(market):
    return MarketBackend(FakeBackend(), market_url="http://market/rl/trainer", token="tok", secret=SECRET,
                         public_url="https://gw.example", http=httpx.AsyncClient(transport=httpx.MockTransport(market)))


async def _no_sleep(seconds):
    pass


async def test_stats_summed_over_sample_completion_rows(run_service):
    service = run_service()
    _register(service)
    await _train(service)
    market = Market()
    await _market_backend(market).post_routing_stats(drain(service.routing_stats)(), _no_sleep)
    # A: completion rows 1, 2 (over 2 + 1); B: completion rows 4, 5 (over 0 + 3); prompt rows never count
    assert sorted(market.posts, key=lambda p: p["job_id"]) == [
        {"job_id": "jobA", "index": 0, "cells_over": 3, "cells": 80},
        {"job_id": "jobB", "index": 0, "cells_over": 3, "cells": 80},
    ]


async def test_a_sample_with_dropped_routing_gets_no_post(run_service):
    service = run_service()
    _register(service)
    service.samples._samples["A"].routing = "not base64!"
    await _train(service)
    # B now owns rows 0..5, of which its completion rows 4, 5
    assert list(service.routing_stats) == [{"job_id": "jobB", "index": 0, "cells_over": 3, "cells": 80}]


async def test_a_long_prompt_counts_only_the_completion_rows(tmp_path):
    prompt, completion = list(range(1, 51)), [51, 52, 53]
    rows = len(prompt) + len(completion) - 1
    # every prompt row over on all layers; completion rows 49, 50, 51 over on 1, 0, 2 layers
    over = [SHAPE.layers] * (len(prompt) - 1) + [1, 0, 2]
    service = TinkerService(StatsBackend(over), make_config(tmp_path, verify_samples=True), routing=DatumRouting(SHAPE))
    task = asyncio.create_task(service.run())
    try:
        blob = _routing(rows, 7)
        service.samples.register("tenant", "L", prompt, completion, [1] * len(completion),
                                 {"miner": "5Miner", "job_id": "jobL", "index": 2},
                                 routing=encode_routing(blob.tobytes()),
                                 routing_sha256=hashlib.sha256(blob.tobytes()).hexdigest())
        tokens = prompt + completion
        n = len(tokens) - 1
        model_id = await created_model(service)
        datum = {"tokens": tokens, "target_tokens": tokens[1:], "target_len": n, "weights": [1.0] * n}
        rid = service.submit("tenant", "forward_backward", fb_payload(model_id, 1, [datum]))
        settled = await await_settled(service, "tenant", rid)
        assert settled.error is None, settled.error
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
    assert list(service.routing_stats) == [{"job_id": "jobL", "index": 2, "cells_over": 3, "cells": 3 * SHAPE.layers}]


async def test_stats_post_failure_does_not_block(run_service, caplog):
    service = run_service()
    _register(service)
    await _train(service)  # settled with the market unreachable: nothing is posted on the batch path
    stat = next(s for s in drain(service.routing_stats)() if s["job_id"] == "jobA")
    market = Market([httpx.Response(503), httpx.ReadTimeout(""), httpx.ReadTimeout(""), httpx.ReadTimeout("")])
    sleeps = []

    async def sleep(seconds):
        sleeps.append(seconds)

    with caplog.at_level(logging.WARNING, logger="miles.tinker.market_sampler"):
        await _market_backend(market).post_routing_stats([stat], sleep)
    assert len(market.posts) == 4, "the first post and 3 retries"
    assert sleeps == [1.0, 2.0, 4.0]
    assert len([r for r in caplog.records if "dropped" in r.getMessage()]) == 1


async def test_a_non_transport_http_error_drops_the_stat_without_killing_the_forwarder(caplog):
    market = Market([httpx.DecodingError("bad body")] * 4 + [httpx.Response(200, json={"ok": True})])
    backend = _market_backend(market)
    stats = collections.deque([{"job_id": "j", "index": 0, "cells_over": 1, "cells": 40}])
    flushes = []

    async def sleep(seconds):
        flushes.append(seconds)
        if len(flushes) == 5:  # after the first flush's 3 retries
            stats.append({"job_id": "j", "index": 1, "cells_over": 0, "cells": 40})
        if len(flushes) > 5:
            raise asyncio.CancelledError

    with caplog.at_level(logging.WARNING, logger="miles.tinker.market_sampler"), suppress(asyncio.CancelledError):
        await backend.forward_routing_stats(drain(stats), sleep=sleep)
    assert [p["index"] for p in market.posts] == [0, 0, 0, 0, 1]
    assert len([r for r in caplog.records if "dropped" in r.getMessage()]) == 1


async def test_a_404_is_final(caplog):
    market = Market([httpx.Response(404, json={"error": "no such commitment"})])
    with caplog.at_level(logging.WARNING, logger="miles.tinker.market_sampler"):
        await _market_backend(market).post_routing_stats([{"job_id": "j", "index": 0, "cells_over": 1, "cells": 40}],
                                                         _no_sleep)
    assert len(market.posts) == 1 and not caplog.records


async def test_no_stats_without_routing_flag(run_service):
    service = run_service(routing=False)
    _register(service, routing=False)
    await _train(service)
    assert not service.routing_stats


async def test_stats_not_posted_twice_on_replayed_batch(run_service):
    service = run_service()
    _register(service)
    await _train(service, seq_id=1)
    await _train(service, seq_id=2)  # the same batch again
    assert len(service.routing_stats) == 4
    market = Market()
    backend = _market_backend(market)
    take = drain(service.routing_stats)
    await backend.post_routing_stats(take(), _no_sleep)
    await _train(service, seq_id=3)
    await backend.post_routing_stats(take(), _no_sleep)
    assert sorted(p["job_id"] for p in market.posts) == ["jobA", "jobB"]


async def test_forward_only_records_no_stats(run_service):
    service = run_service()
    _register(service)
    model_id = await created_model(service)
    rid = service.submit("tenant", "forward_only", fb_payload(model_id, 1, [_datum()]))
    settled = await await_settled(service, "tenant", rid)
    assert settled.error is None and not service.routing_stats


async def test_the_stats_forwarder_posts_the_stats():
    market = Market()
    backend = _market_backend(market)
    queue = collections.deque([{"job_id": "j", "index": 1, "cells_over": 0, "cells": 40}])
    flushes = []

    async def sleep(seconds):
        flushes.append(seconds)
        if len(flushes) > 1:
            raise asyncio.CancelledError

    with suppress(asyncio.CancelledError):
        await backend.forward_routing_stats(drain(queue), sleep=sleep)
    assert market.posts == [{"job_id": "j", "index": 1, "cells_over": 0, "cells": 40}] and not queue


async def test_runtime_returns_routing_over_per_datum():
    import torch

    from miles.tinker.runtime import MilesBackend

    backend = MilesBackend(trainer=None, router_url="http://router", lora_layout=None)

    async def fake_call_trainer(method, batch_id, train_data):
        return [{"per_datum": [{"sample_index": 0, "loss": 1.0, "logprobs": torch.tensor([-0.1, -0.2]),
                                "routing_over": torch.tensor([0, 3], dtype=torch.int32)}]}]

    backend._call_trainer = fake_call_trainer
    n = 2
    datum = {"tokens": [1, 2, 3], "target_tokens": [2, 3], "target_len": n, "weights": [1.0] * n}
    [output] = await backend.forward_backward(1, [(0, datum)], "cross_entropy", {})
    assert output["routing_over"] == [0, 3]


def _service(tmp_path, routing):
    return TinkerService(StatsBackend(), make_config(tmp_path, verify_samples=True),
                         routing=DatumRouting(SHAPE) if routing else None)


@pytest.mark.parametrize("routing", [True, False])
async def test_the_gateway_forwards_the_stats_only_on_a_routing_base(tmp_path, routing):
    from miles.tinker.market_sampler import market_forwarders

    service = _service(tmp_path, routing)
    service.sample_verdicts.append({"sample_id": "s"})
    service.routing_stats.append({"job_id": "j", "index": 0, "cells_over": 1, "cells": 40})
    calls = []

    class Recorder:
        async def forward_verdicts(self, take, sleep):
            calls.append(("verdicts", take()))

        async def forward_routing_stats(self, take, sleep):
            calls.append(("stats", take()))

    for forwarder in market_forwarders(Recorder(), service):
        await forwarder
    expected = [("verdicts", [{"sample_id": "s"}])]
    if routing:
        expected.append(("stats", [{"job_id": "j", "index": 0, "cells_over": 1, "cells": 40}]))
    assert calls == expected


async def test_hanging_stats_posts_do_not_delay_the_verdicts(tmp_path):
    from miles.tinker.market_sampler import market_forwarders

    verdicts, stats_timeouts, never = [], [], asyncio.Event()

    async def market(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/routing-stats"):
            stats_timeouts.append(request.extensions["timeout"]["read"])
            await never.wait()
        verdicts.extend(json.loads(request.content)["verdicts"])
        return httpx.Response(200, json={"ok": True})

    backend = MarketBackend(FakeBackend(), market_url="http://market/rl/trainer", token="tok", secret=SECRET,
                            public_url="https://gw.example", http=httpx.AsyncClient(transport=httpx.MockTransport(market)))
    service = _service(tmp_path, True)
    service.routing_stats.append({"job_id": "j", "index": 0, "cells_over": 1, "cells": 40})
    service.sample_verdicts.append({"sample_id": "s1"})

    async def sleep(seconds):
        await asyncio.sleep(0.01)

    tasks = [asyncio.create_task(f) for f in market_forwarders(backend, service, sleep)]
    try:
        for _ in range(100):
            await asyncio.sleep(0.01)
            if verdicts:
                break
        service.sample_verdicts.append({"sample_id": "s2"})
        for _ in range(100):
            await asyncio.sleep(0.01)
            if len(verdicts) == 2:
                break
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    assert stats_timeouts == [10.0], "the stats post hangs, with a 10 s timeout"
    assert verdicts == [{"sample_id": "s1"}, {"sample_id": "s2"}]
