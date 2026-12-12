"""Reliquary Tinker mode: a named save's files mirrored to the market's private bucket.

The gateway holds no bucket key: the market (``<market_url>/tinker/checkpoints/*``, the sampler's base URL and token)
grants presigned PUT and GET URLs for keys under ``reliquary/tinker-checkpoints/<task_id>/`` and keeps the order's
checkpoint index. A save is ``uploads`` (one PUT URL per file), the PUTs, then ``commit`` (sizes and sha256s).

Keys are ``<prefix>/<model_id>/<kind>/<name>/<commit_id>/<file>``, each segment ``[A-Za-z0-9._-]``: ':' in a model id
or name (SDK session ids) and '/' in a file's relative path become '..', so a name already holding '..' is refused
(it could collide).
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import re

import httpx

from miles.tinker.core.types import MirrorError

PREFIX = "reliquary/tinker-checkpoints"
PUT_ATTEMPTS = 2
PUT_CONCURRENCY = 4
CHUNK_BYTES = 8 << 20
_SEGMENT = re.compile(r"[A-Za-z0-9._-]{1,128}")
_FILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_TASK_IN_URL = re.compile(r"/rl/([a-z0-9][a-z0-9-]{0,62})/trainer/?$")


def task_id_from_market_url(market_url: str) -> str | None:
    """A pod's market is ``<front>/rl/<task_id>/trainer``."""
    match = _TASK_IN_URL.search(market_url)
    return match.group(1) if match else None


def _segment(value: str, sep: str, pattern: re.Pattern) -> str:
    if ".." in value:
        raise MirrorError(f"{value!r} cannot be mirrored: '..' is reserved", code="scope")
    out = value.replace(sep, "..")
    if out in (".", "..") or not pattern.fullmatch(out):
        raise MirrorError(f"{value!r} cannot be mirrored: use letters, digits, '.', '_' or '-' (128 at most)", code="scope")
    return out


def _error(reply: httpx.Response, what: str) -> MirrorError:
    try:
        code = reply.json().get("error")
    except ValueError:
        code = None
    return MirrorError(f"market refused {what} ({reply.status_code}: {code or reply.text[:200]})", code=code if reply.status_code in (403, 409, 413) else None)


class CheckpointMirror:
    def __init__(self, market_url: str, token: str, *, task_id: str, http: httpx.AsyncClient | None = None, put_concurrency: int = PUT_CONCURRENCY) -> None:
        self.market_url = market_url.rstrip("/")
        self.task_id = task_id
        self._headers = {"Authorization": f"Bearer {token}"}
        # a few hundred MB per PUT: no read timeout between chunks beyond this
        self._http = http or httpx.AsyncClient(timeout=httpx.Timeout(120.0))
        self._puts = asyncio.Semaphore(put_concurrency)

    def _ids(self, model_id: str, kind: str, name: str) -> tuple[str, str, str]:
        return _segment(model_id, ":", _SEGMENT), _segment(kind, ":", _SEGMENT), _segment(name, ":", _SEGMENT)

    def _key(self, ids: tuple[str, str, str], commit_id: str, file: str) -> str:
        return "/".join((PREFIX, self.task_id, *ids, _segment(commit_id, ":", _SEGMENT), _segment(file, "/", _FILE)))

    async def _call(self, route: str, body: dict, what: str) -> dict:
        try:
            reply = await self._http.post(f"{self.market_url}/tinker/checkpoints/{route}", json=body, headers=self._headers)
        except httpx.HTTPError as error:
            raise MirrorError(f"market unreachable ({what}): {error}") from None
        if reply.status_code != 200:
            raise _error(reply, what)
        return reply.json()

    async def read_urls(self, keys: list[str]) -> dict[str, str]:
        return (await self._call("reads", {"keys": keys}, "the download"))["urls"]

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
        hashes = await asyncio.gather(*(self._put(urls[key], os.path.join(root_dir, f), size) for key, f, size in zip(keys, files, sizes, strict=False)))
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
