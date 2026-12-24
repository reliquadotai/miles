"""Reliquary Tinker mode: the gateway's ``sample`` served by the miners of a ``tinker:<base>`` market.

``MarketBackend`` wraps the training backend and replaces only ``sample``:

* the sampler adapter (the committed export ``lora_path``) is packed as one uncompressed tar, named by its sha256 and
  served by this gateway at ``<public_url>/market/adapters/<sha256>`` (every run is public: miners need the weights);
* the job's nonce is ``HMAC(secret, job id)``: only this gateway can key the draw, so no miner precomputes it;
* the job goes to the market (``POST /tinker/jobs``) and its result is long-polled (``GET .../result``);
* each returned sequence carries the draw keys THIS gateway derives from the nonce (``draw_keys``), never the
  miner's, and who drew it (``draw_meta``): the service registers it, and the training forward that uses it verifies
  it and reports the verdict (``forward_verdicts``, posted to ``/tinker/verdicts`` for pay);
* on a routing base (``routing=True``) each job asks for ``routing: "upload"`` and each sequence keeps the market's
  ``routing`` and ``routing_sha256``, registered with the sample; the verdict sender also posts, once per sample,
  the routing statistic the market's group rule reads (``/tinker/routing-stats``).

Not served through the market: prompt logprobs (no prefill path on the miners) and string stop sequences (the draw
is over tokens: stop token ids only).
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import io
import itertools
import logging
import os
import tarfile
import time
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from contextlib import suppress
from pathlib import Path

import httpx

from miles.tinker.core.types import UserInputError

logger = logging.getLogger(__name__)

RESULT_POLL_S = 20.0
SAMPLE_TIMEOUT_S = 900.0              # the wait for a miner, on top of the generation time below
# The market's own lease floors (reliquary tinker_market/jobs.py): a miner within its lease is never given up on.
LEASE_TOKENS_PER_S = 8.0
PREFILL_FLOOR_TOK_S = 2000.0
VERDICT_FLUSH_S = 10.0
RETRY_BACKOFF_S = (1.0, 2.0, 4.0, 8.0, 15.0)
ROUTING_STATS_RETRIES = 3
ROUTING_STATS_TIMEOUT_S = 10.0
ROUTING_STATS_CONCURRENCY = 32
# (job_id, index) already posted, oldest dropped first
ROUTING_STATS_SEEN = 200_000


class _Unreachable(Exception):
    pass


def pack_adapter(path: str) -> bytes:
    """The adapter dir as a deterministic tar (sorted names, zero mtimes): one export, one sha256."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for file in sorted(p for p in Path(path).rglob("*") if p.is_file()):
            info = tarfile.TarInfo(str(file.relative_to(path)))
            info.size = file.stat().st_size
            info.mtime = 0
            with file.open("rb") as handle:
                tar.addfile(info, handle)
    return buf.getvalue()


def job_nonce(secret: bytes, job_id: str) -> str:
    return hmac.new(secret, job_id.encode(), hashlib.sha256).hexdigest()[:32]


def _draw_keys(nonce: str, rollout_index: int, length: int) -> list[int]:
    from reliquary.tinker_market.miner import draw_keys

    return draw_keys(nonce, rollout_index, length)


def generation_s(prompt_tokens: int, max_tokens: int) -> float:
    return prompt_tokens / PREFILL_FLOOR_TOK_S + max_tokens / LEASE_TOKENS_PER_S


class MarketBackend:
    def __init__(self, backend, *, market_url: str, token: str, secret: bytes, public_url: str,
                 http: httpx.AsyncClient | None = None, sample_timeout_s: float = SAMPLE_TIMEOUT_S,
                 draw_keys: Callable[[str, int, int], list[int]] = _draw_keys,
                 now: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], Awaitable] = asyncio.sleep, routing: bool = False) -> None:
        self._backend = backend
        self.routing = routing
        self._warned_no_routing = False
        self.market_url = market_url.rstrip("/")
        self.public_url = public_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {token}"}
        self._secret = secret
        # Every sample call holds a connection for its long-poll: an RL step's thousands of calls must never wait
        # for a pooled one (httpx's default 100 connections and pool timeout failed them, "market unreachable").
        self._http = http or httpx.AsyncClient(
            timeout=httpx.Timeout(RESULT_POLL_S + 30, pool=None),
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=512))
        self.sample_timeout_s = sample_timeout_s
        self._draw_keys = draw_keys
        self._now = now
        self._sleep = sleep
        self.adapters: dict[str, bytes] = {}          # sha256 -> tar, served to miners
        self._stats_seen: OrderedDict[tuple[str, int], None] = OrderedDict()
        self._packed: dict[str, str] = {}             # adapter path -> sha256

    def __getattr__(self, name):
        return getattr(self._backend, name)

    def _adapter(self, lora_path: str | None) -> dict | None:
        if lora_path is None:
            return None
        sha = self._packed.get(lora_path)
        if sha is None:
            blob = pack_adapter(lora_path)
            sha = hashlib.sha256(blob).hexdigest()
            self.adapters[sha] = blob
            self._packed[lora_path] = sha
        return {"sha256": sha, "url": f"{self.public_url}/market/adapters/{sha}"}

    async def sample(self, payload: dict, lora_name: str | None, lora_path: str | None = None) -> dict:
        if payload.get("prompt_logprobs") or payload.get("topk_prompt_logprobs"):
            raise UserInputError("prompt logprobs are not served by the sample market")
        params = payload["sampling_params"]
        stop = params.get("stop")
        if stop is not None and stop != [] and not all(isinstance(s, int) for s in stop):
            raise UserInputError("the sample market stops on token ids only (stop=[ids])")
        temperature = params.get("temperature")
        temperature = 1.0 if temperature is None else float(temperature)
        if not temperature > 0:
            raise UserInputError("the sample market needs a positive temperature")
        job_id = uuid.uuid4().hex
        nonce = job_nonce(self._secret, job_id)
        job = {"job_id": job_id, "prompt_tokens": list(payload["prompt_tokens"]),
               "num_samples": int(payload.get("num_samples", 1)), "max_tokens": int(params["max_tokens"]),
               "temperature": temperature, "stop": list(stop or []), "adapter": self._adapter(lora_path),
               "nonce": nonce}
        if payload.get("images"):
            job["images"] = list(payload["images"])     # data URIs, in prompt order: miners started with images
        if self.routing:
            job["routing"] = "upload"
        deadline = (self._now() + self.sample_timeout_s
                    + generation_s(len(job["prompt_tokens"]), job["max_tokens"]))
        jobs = f"{self.market_url}/tinker/jobs"
        try:
            # A retried POST is a no-op on the market (same job id): safe to resend after a lost reply.
            reply = await self._call("POST", jobs, deadline, json=job)
            if reply.status_code != 200:
                return {"error": f"market refused the job: {reply.text}"}
            while True:
                if self._now() > deadline:
                    with suppress(httpx.HTTPError):
                        await self._http.delete(f"{jobs}/{job_id}", headers=self._headers)
                    return {"error": "no miner answered in time"}
                reply = await self._call("GET", f"{jobs}/{job_id}/result", deadline,
                                         params={"wait_s": RESULT_POLL_S})
                try:
                    result = reply.json()
                except ValueError:
                    return {"error": f"market: HTTP {reply.status_code} {reply.text[:200]}"}
                if result.get("state") == "done":
                    break
                if result.get("state") == "failed":
                    return {"error": f"sample job failed: {result.get('error')}"}
                if reply.status_code != 200:
                    return {"error": f"market: {result}"}
        except _Unreachable as error:
            return {"error": f"market unreachable: {error}"}
        sequences = []
        for index, seq in enumerate(result["sequences"]):
            tokens = list(seq["tokens"])
            sequence = {"tokens": tokens, "logprobs": list(seq["logprobs"]),
                        "stop_reason": seq["stop_reason"],
                        "draw_keys": self._draw_keys(nonce, index, len(tokens)),
                        "draw_meta": {"miner": result["miner"], "job_id": job_id, "index": index}}
            if self.routing:
                sequence["routing"] = seq.get("routing")
                sequence["routing_sha256"] = seq.get("routing_sha256")
                if sequence["routing"] is None and not self._warned_no_routing:
                    self._warned_no_routing = True
                    logger.warning("--tinker-routing is set but the market delivered a sequence without routing "
                                   "(job %s): such samples take the router's own choice", job_id)
            sequences.append(sequence)
        return {"sequences": sequences}

    async def _call(self, method: str, url: str, deadline: float, **kw) -> httpx.Response:
        """One market call, retried on network errors and proxy 5xx (the market itself never answers 5xx)."""
        for attempt in itertools.count():
            try:
                reply = await self._http.request(method, url, headers=self._headers, **kw)
                if reply.status_code < 500:
                    return reply
                problem = f"HTTP {reply.status_code}"
            except httpx.TransportError as error:
                problem = f"{type(error).__name__} {error}".strip()
            if self._now() >= deadline:
                raise _Unreachable(problem)
            logger.warning("market %s %s: %s; retrying", method, url, problem)
            await self._sleep(RETRY_BACKOFF_S[min(attempt, len(RETRY_BACKOFF_S) - 1)])
        raise AssertionError("unreachable")

    async def forward_verdicts(self, take: Callable[[], list[dict]],
                               sleep: Callable[[float], Awaitable] = asyncio.sleep) -> None:
        """Posts the service's sample verdicts to the market every ``VERDICT_FLUSH_S`` (kept on failure)."""
        pending: list[dict] = []
        while True:
            await sleep(VERDICT_FLUSH_S)
            pending.extend(take())
            if pending:
                try:
                    reply = await self._http.post(f"{self.market_url}/tinker/verdicts", json={"verdicts": pending},
                                                  headers=self._headers)
                    if reply.status_code == 200:
                        pending = []
                except httpx.HTTPError as error:
                    logger.warning("verdicts not delivered (%s); kept for the next flush", error)

    async def forward_routing_stats(self, take: Callable[[], list[dict]],
                                    sleep: Callable[[float], Awaitable] = asyncio.sleep) -> None:
        """Posts the service's routing statistics every ``VERDICT_FLUSH_S``; its own task, so a slow stats route
        never delays the verdicts."""
        while True:
            await sleep(VERDICT_FLUSH_S)
            await self.post_routing_stats(take(), sleep)

    async def post_routing_stats(self, stats: list[dict],
                                 sleep: Callable[[float], Awaitable] = asyncio.sleep) -> None:
        """One ``POST /tinker/routing-stats`` per ``(job_id, index)`` not posted before."""
        fresh = []
        for stat in stats:
            key = (stat["job_id"], stat["index"])
            if key in self._stats_seen:
                continue
            self._stats_seen[key] = None
            if len(self._stats_seen) > ROUTING_STATS_SEEN:
                self._stats_seen.popitem(last=False)
            fresh.append(stat)
        gate = asyncio.Semaphore(ROUTING_STATS_CONCURRENCY)

        async def post(stat: dict) -> None:
            async with gate:
                await self._post_routing_stat(stat, sleep)

        await asyncio.gather(*(post(stat) for stat in fresh))

    async def _post_routing_stat(self, stat: dict, sleep: Callable[[float], Awaitable]) -> None:
        """5xx and httpx errors are retried ``ROUTING_STATS_RETRIES`` times, then the statistic is dropped; a 404
        (commitment unknown or expired) is final."""
        url = f"{self.market_url}/tinker/routing-stats"
        for attempt in range(ROUTING_STATS_RETRIES + 1):
            try:
                reply = await self._http.post(url, json=stat, headers=self._headers, timeout=ROUTING_STATS_TIMEOUT_S)
                if reply.status_code == 404:
                    logger.debug("routing stats %s/%s: no such commitment", stat["job_id"], stat["index"])
                    return
                if reply.status_code < 500:
                    if reply.status_code != 200:
                        logger.warning("routing stats %s/%s refused: HTTP %s %s", stat["job_id"], stat["index"],
                                       reply.status_code, reply.text[:200])
                    return
                problem = f"HTTP {reply.status_code}"
            # any httpx error (a decoding error too): the forwarder task must outlive it
            except httpx.HTTPError as error:
                problem = f"{type(error).__name__} {error}".strip()
            if attempt < ROUTING_STATS_RETRIES:
                await sleep(RETRY_BACKOFF_S[attempt])
        logger.warning("routing stats %s/%s not delivered (%s); dropped", stat["job_id"], stat["index"], problem)


def drain(queue) -> Callable[[], list[dict]]:
    def take() -> list[dict]:
        out = []
        while queue:
            out.append(queue.popleft())
        return out

    return take


def market_forwarders(market: MarketBackend, service,
                      sleep: Callable[[float], Awaitable] = asyncio.sleep) -> list[Awaitable[None]]:
    """The gateway's market forwarders, one task each: the verdicts; on a routing base also the routing
    statistics."""
    forwarders = [market.forward_verdicts(drain(service.sample_verdicts), sleep)]
    if service.routing is not None:
        forwarders.append(market.forward_routing_stats(drain(service.routing_stats), sleep))
    return forwarders


def mount_adapter_route(app, market: MarketBackend) -> None:
    """``GET /market/adapters/{sha256}``: the tar of an adapter this gateway sent to the market."""
    from fastapi import Response

    @app.get("/market/adapters/{sha256}")
    async def adapter(sha256: str):
        blob = market.adapters.get(sha256)
        if blob is None:
            return Response(status_code=404)
        return Response(blob, media_type="application/x-tar")


def market_settings() -> tuple[str, bytes]:
    token = os.environ.get("RELIQUARY_TINKER_MARKET_TOKEN", "")
    secret = os.environ.get("RELIQUARY_TINKER_NONCE_SECRET", "")
    if not token or len(secret) < 32:
        raise ValueError("Tinker mode needs RELIQUARY_TINKER_MARKET_TOKEN and RELIQUARY_TINKER_NONCE_SECRET "
                         "(32+ characters)")
    return token, secret.encode()
