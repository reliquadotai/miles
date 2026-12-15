"""Reliquary Tinker mode: a weights state missing from this pod's disk, fetched back from the market's bucket.

A pod that replaces a lost one starts on an empty checkpoint root while the market's index still holds the order's
named saves (``miles.tinker.mirror``). Before a load or a ``weights_info``, the state's files are downloaded through
the market's presigned GETs into a staging dir, each checked against the index's size and sha256, then committed under
the index's commit id; nothing is committed unless every file checks.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import shutil
import tempfile

import httpx

from miles.tinker.core.types import MirrorError, UserInputError
from miles.tinker.core.utils import bucket_segment, parse_tinker_path, resolve_checkpoint_dir
from miles.tinker.mirror import _FILE, CHUNK_BYTES, _all_or_none

logger = logging.getLogger(__name__)

GET_ATTEMPTS = 2
GET_CONCURRENCY = 4
# a commit id as the adapter commit library writes it
_COMMIT_ID = re.compile(r"[0-9a-f]{16}")
# written by the gateway itself, never taken from the bucket (it names the checkpoint's owner)
_PRIVATE_FILES = ("tenant.json",)
_STAGING = ".restoring"


def _local_name(bucket_name: str) -> str:
    """A bucket file name back to its relative path (``adapter_state--.metadata`` -> ``adapter_state/.metadata``)."""
    relative = bucket_name.replace("--", "/")
    parts = relative.split("/")
    if (
        any(part in ("", ".", "..") for part in parts)
        or relative in _PRIVATE_FILES
        or bucket_segment(relative, "/", _FILE, "-") != bucket_name
    ):
        raise UserInputError(f"the market lists a file this gateway does not restore: {bucket_name!r}")
    return relative


class CheckpointRestorer:
    def __init__(self, mirror, backend, checkpoint_root: str, http: httpx.AsyncClient | None = None) -> None:
        self.mirror = mirror
        self.backend = backend
        self.checkpoint_root = checkpoint_root
        # presigned GETs carry their own credential
        self._http = http or httpx.AsyncClient(timeout=httpx.Timeout(120.0))
        self._gets = asyncio.Semaphore(GET_CONCURRENCY)
        # one gateway per root: whatever a crashed restore staged is garbage
        self._staging = os.path.join(checkpoint_root, _STAGING)
        shutil.rmtree(self._staging, ignore_errors=True)

    async def restore(self, tenant: str, tinker_path: str) -> bool:
        """Fetch and commit ``tinker_path`` for ``tenant``; False when it is not a weights state, is on this disk
        already, or the market does not index it."""
        model_id, kind, name = parse_tinker_path(tinker_path)
        if kind != "weights":
            return False
        checkpoint_dir = resolve_checkpoint_dir(self.checkpoint_root, model_id, kind, name)
        if os.path.exists(checkpoint_dir):
            return False
        try:
            entry, urls = await self.mirror.read_checkpoint(model_id, kind, name)
        except MirrorError as error:
            if error.code == "missing":
                return False
            raise
        commit_id, files = entry.get("commit_id"), entry.get("files")
        if not isinstance(commit_id, str) or not _COMMIT_ID.fullmatch(commit_id) or not files:
            raise MirrorError(f"the market's entry for {tinker_path} is malformed")
        locals_ = {f["name"]: _local_name(f["name"]) for f in files}
        if len(set(locals_.values())) != len(files) or set(urls) != set(locals_):
            raise MirrorError(f"the market's entry for {tinker_path} is malformed")
        os.makedirs(self._staging, exist_ok=True)
        staging = tempfile.mkdtemp(dir=self._staging)
        try:
            await _all_or_none([
                self._fetch(urls[f["name"]], os.path.join(staging, locals_[f["name"]]), f["name"], f["size"], f["sha256"])
                for f in files
            ])
            await asyncio.to_thread(
                self.backend.install_restored_checkpoint, os.path.dirname(checkpoint_dir), name, tenant, commit_id, staging
            )
        finally:
            await asyncio.to_thread(shutil.rmtree, staging, True)
        hashes = ",".join(f"{f['name']}:{f['sha256']}" for f in sorted(files, key=lambda f: f["name"]))
        logger.info(f"restored {tinker_path} commit={commit_id} sha256={hashes}")
        return True

    async def _fetch(self, url: str, path: str, name: str, size: int, sha256: str) -> None:
        """One file, in chunks, hashed as it lands; a transport failure is retried, a wrong file is refused."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        async with self._gets:
            last = None
            for _ in range(GET_ATTEMPTS):
                digest, seen = hashlib.sha256(), 0
                try:
                    async with self._http.stream("GET", url) as reply:
                        if reply.status_code != 200:
                            last = f"{reply.status_code}: {(await reply.aread())[:200]!r}"
                            continue
                        with open(path, "wb") as handle:
                            async for chunk in reply.aiter_bytes(CHUNK_BYTES):
                                seen += len(chunk)
                                if seen > size:
                                    break
                                digest.update(chunk)
                                await asyncio.to_thread(handle.write, chunk)
                except httpx.HTTPError as error:
                    last = str(error)
                    continue
                if seen != size or digest.hexdigest() != sha256:
                    raise UserInputError(
                        f"{name} does not match the market's index (size {seen}, expected {size}; sha256 "
                        f"{digest.hexdigest() if seen == size else '-'}, expected {sha256}); nothing restored"
                    )
                return
            raise MirrorError(f"download of {name} failed ({last})")
