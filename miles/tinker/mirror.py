"""Reliquary Tinker mode: a named save's files mirrored to the market's private bucket.

The gateway holds no bucket key: the market (``<market_url>/tinker/checkpoints/*``, the sampler's base URL and token)
grants presigned PUT and GET URLs for keys under ``reliquary/tinker-checkpoints/<task_id>/`` and keeps the order's
checkpoint index. A save is ``uploads`` (one PUT URL per file), the PUTs, then ``commit`` (sizes and sha256s).

Keys are ``<prefix>/<model_id>/<kind>/<name>/<commit_id>/<file>``, each segment ``[A-Za-z0-9._-]``: ':' in a model id
or name (SDK session ids) becomes '..', and '/' in a file's relative path '--' (DCP writes ``adapter_state/.metadata``,
so a file's separator cannot be dots). A value holding the doubled mark, or the mark touching the separator, is
refused, so the mapping is injective: a run of one mark is the mark, a run of 2k is k separators.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import logging
import os
import re
import time
from collections.abc import Awaitable, Callable

import httpx

from miles.tinker.core.types import MirrorError
from miles.tinker.core.utils import BUCKET_SEGMENT as _SEGMENT
from miles.tinker.core.utils import bucket_segment

logger = logging.getLogger(__name__)

PREFIX = "reliquary/tinker-checkpoints"
PUT_ATTEMPTS = 2
PUT_CONCURRENCY = 4
# A market restart takes one to two minutes: a save waits for it instead of failing the training loop.
CALL_RETRY_S = 600.0
CALL_BACKOFF_S = (1.0, 2.0, 4.0, 8.0, 15.0)
CHUNK_BYTES = 8 << 20
_FILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_TASK_IN_URL = re.compile(r"/rl/([a-z0-9][a-z0-9-]{0,62})/trainer/?$")


def task_id_from_market_url(market_url: str) -> str | None:
    """A pod's market is ``<front>/rl/<task_id>/trainer``."""
    match = _TASK_IN_URL.search(market_url)
    return match.group(1) if match else None


def _error(reply: httpx.Response, what: str) -> MirrorError:
    try:
        code = reply.json().get("error")
    except ValueError:
        code = None
    return MirrorError(f"market refused {what} ({reply.status_code}: {code or reply.text[:200]})", code=code if reply.status_code in (403, 409, 413) else None)


class CheckpointMirror:
    def __init__(self, market_url: str, token: str, *, task_id: str, http: httpx.AsyncClient | None = None, put_concurrency: int = PUT_CONCURRENCY, now: Callable[[], float] = time.monotonic, sleep: Callable[[float], Awaitable] = asyncio.sleep) -> None:
        self.market_url = market_url.rstrip("/")
        self.task_id = task_id
        self._headers = {"Authorization": f"Bearer {token}"}
        # a few hundred MB per PUT: no read timeout between chunks beyond this
        self._http = http or httpx.AsyncClient(timeout=httpx.Timeout(120.0))
        self._puts = asyncio.Semaphore(put_concurrency)
        self._now, self._sleep = now, sleep

    def _ids(self, model_id: str, kind: str, name: str) -> tuple[str, str, str]:
        return bucket_segment(model_id, ":", _SEGMENT), bucket_segment(kind, ":", _SEGMENT), bucket_segment(name, ":", _SEGMENT)

    def _key(self, ids: tuple[str, str, str], commit_id: str, file: str) -> str:
        return "/".join((PREFIX, self.task_id, *ids, bucket_segment(commit_id, ":", _SEGMENT), bucket_segment(file, "/", _FILE, "-")))

    async def _call(self, route: str, body: dict, what: str) -> dict:
        """One market call, retried on network errors and 5xx (the market restarting) for ``CALL_RETRY_S``. Every route
        may be repeated after a lost reply: grants are stateless, a commit or a delete writes the same index again."""
        deadline = self._now() + CALL_RETRY_S
        for attempt in itertools.count():
            try:
                reply = await self._http.post(f"{self.market_url}/tinker/checkpoints/{route}", json=body, headers=self._headers)
                if reply.status_code == 200:
                    return reply.json()
                error = _error(reply, what)
                if reply.status_code < 500:
                    raise error
            except httpx.HTTPError as problem:
                error = MirrorError(f"market unreachable ({what}): {problem}")
            if self._now() >= deadline:
                raise error
            logger.warning("%s; retrying", error)
            await self._sleep(CALL_BACKOFF_S[min(attempt, len(CALL_BACKOFF_S) - 1)])
        raise AssertionError("unreachable")

    async def read_urls(self, keys: list[str]) -> dict[str, str]:
        return (await self._call("reads", {"keys": keys}, "the download"))["urls"]

    async def read_checkpoint(self, model_id: str, kind: str, name: str) -> tuple[dict, dict[str, str]]:
        """An indexed checkpoint's entry and a GET url per bucket file name; MirrorError code ``missing`` when the
        market does not index it."""
        model, kind, name = self._ids(model_id, kind, name)
        reply = await self._call("reads", {"model_id": model, "kind": kind, "name": name}, "the restore")
        return reply["entry"], reply["urls"]

    async def checkpoint_urls(self, model_id: str, kind: str, name: str, commit_id: str, files: list[str]) -> dict[str, str]:
        ids = self._ids(model_id, kind, name)
        keys = {f: self._key(ids, commit_id, f) for f in files}
        urls = await self.read_urls(list(keys.values()))
        return {f: urls[key] for f, key in keys.items()}

    async def delete(self, model_id: str, kind: str, name: str) -> None:
        model, kind, name = self._ids(model_id, kind, name)
        await self._call("delete", {"model_id": model, "kind": kind, "name": name}, "the delete")

    async def upload(self, model_id: str, kind: str, name: str, commit_id: str, root_dir: str, files: list[str], *, ttl_seconds: int | None, created_at: float) -> dict:
        """Grants, the PUTs (sha256 taken while each file is read), then the commit; the index holds the save only
        once this returns."""
        ids = self._ids(model_id, kind, name)
        keys = [self._key(ids, commit_id, f) for f in files]
        sizes = [os.path.getsize(os.path.join(root_dir, f)) for f in files]
        urls = (await self._call("uploads", {"keys": keys, "sizes": sizes}, "the upload grant"))["urls"]
        hashes = await _all_or_none([self._put(urls[key], os.path.join(root_dir, f), size) for key, f, size in zip(keys, files, sizes, strict=True)])
        record = {"model_id": ids[0], "kind": ids[1], "name": ids[2], "commit_id": commit_id, "created_at": created_at, "ttl_seconds": ttl_seconds, "files": [{"name": key.rsplit("/", 1)[1], "size": size, "sha256": sha} for key, size, sha in zip(keys, sizes, hashes, strict=False)]}
        return (await self._call("commit", record, "the commit"))["entry"]

    async def _put(self, url: str, path: str, size: int) -> str:
        async with self._puts:
            last = None
            for _ in range(PUT_ATTEMPTS):
                digest = hashlib.sha256()
                try:
                    reply = await self._http.put(url, content=_read(path, size, digest), headers={"Content-Length": str(size)})
                    if reply.status_code == 200:
                        return digest.hexdigest()
                    last = f"{reply.status_code}: {reply.text[:200]}"
                except httpx.HTTPError as error:
                    last = str(error)
            raise MirrorError(f"upload of {os.path.basename(path)} failed ({last})")


async def _all_or_none(coros: list) -> list:
    """Every result in order; the first failure cancels the rest (their outcomes retrieved) and is raised."""
    tasks = [asyncio.ensure_future(c) for c in coros]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
    finally:
        pending = [t for t in tasks if not t.done()]
        for t in pending:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    for t in tasks:
        if not t.cancelled() and t.exception() is not None:
            raise t.exception()
    return [t.result() for t in tasks]


async def _read(path: str, size: int, digest):
    """The file in chunks, hashed as it goes; a file that changes size mid-read fails the PUT."""
    seen = 0
    with open(path, "rb") as handle:
        while chunk := await asyncio.to_thread(handle.read, CHUNK_BYTES):
            digest.update(chunk)
            seen += len(chunk)
            yield chunk
    if seen != size:
        raise MirrorError(f"{os.path.basename(path)} changed while it uploaded")
