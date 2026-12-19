"""Tinker mode on a routing base: each miner sample's routing, and the routing rows of a training datum.

Canonical routing: uint8, C order, shape (rows, layers, top_k), experts sorted ascending within each (row, layer),
rows = prompt length + completion length - 1. Transport: base64 of zlib level 6 of the canonical bytes. The same
rules as the market's ``reliquary.moe.routing``.

The sample registry keeps each sample's transport text. At submit a datum gets a ``PendingRouting`` (its matched
samples' offsets and transport texts); the int32 rows are decoded when the batch's train data is built. A sample
matched at datum offset ``start`` covers datum rows ``[start, start + rows)``; rows no sample covers stay ``NATURAL``.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import logging
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from miles.utils.replay_base import NATURAL

logger = logging.getLogger(__name__)

# a safety cap over the exact size: 128k rows at 40 layers x top-8
DEFAULT_MAX_BYTES = 128 * 1024 * 40 * 8


class RoutingInvalid(ValueError):
    pass


@dataclass(frozen=True)
class RoutingShape:
    layers: int
    top_k: int
    experts: int


def parse_routing_shape(text: str) -> RoutingShape:
    """``--tinker-routing L,K,E``."""
    try:
        layers, top_k, experts = (int(part) for part in text.split(","))
    except ValueError as error:
        raise ValueError(f"--tinker-routing takes layers,top_k,experts, got {text!r}") from error
    if not (layers > 0 and 0 < top_k <= experts <= 256):
        raise ValueError(f"--tinker-routing needs layers > 0 and 0 < top_k <= experts <= 256, got {text!r}")
    return RoutingShape(layers, top_k, experts)


def encode_routing(canonical: bytes) -> str:
    return base64.b64encode(zlib.compress(canonical, 6)).decode("ascii")


def decode_routing(text: str, shape: RoutingShape, rows: int, *, max_bytes: int) -> np.ndarray:
    """The canonical routing of ``rows`` rows, uint8 ``(rows, layers, top_k)``; ``RoutingInvalid`` otherwise."""
    try:
        raw = base64.b64decode(text, validate=True)
        d = zlib.decompressobj()
        data = d.decompress(raw, max_bytes + 1)
    except (binascii.Error, zlib.error, ValueError, TypeError) as e:
        raise RoutingInvalid(f"undecodable routing: {e}") from e
    if len(data) > max_bytes or d.unconsumed_tail:
        raise RoutingInvalid(f"routing larger than {max_bytes} bytes")
    if len(data) != rows * shape.layers * shape.top_k:
        raise RoutingInvalid("routing length does not match rows")
    arr = np.frombuffer(data, dtype=np.uint8).reshape(rows, shape.layers, shape.top_k)
    if arr.size and arr.max() >= shape.experts:
        raise RoutingInvalid("expert id out of range")
    # as the market: order within a (row, layer) is free, duplicates are not
    arr = np.sort(arr, axis=-1)
    if shape.top_k > 1 and (arr[..., 1:] == arr[..., :-1]).any():
        raise RoutingInvalid("duplicate expert within a layer")
    return arr


def routing_rows_for(matches: Sequence[tuple[int, np.ndarray]], n_rows: int, shape: RoutingShape,
                     owner: np.ndarray | None = None) -> np.ndarray:
    """int32 ``(n_rows, layers, top_k)`` from ``(start, routing)`` pairs; by start, a row keeps the first routing
    that covers it; ``NATURAL`` where none does. ``owner``, if given, gets each row's pair index (-1: none)."""
    out = np.full((n_rows, shape.layers, shape.top_k), NATURAL, dtype=np.int32)
    free = np.ones(n_rows, dtype=bool)
    for i in sorted(range(len(matches)), key=lambda i: matches[i][0]):
        start, routing = matches[i]
        end = min(start + len(routing), n_rows)
        if end <= start:
            continue
        take = free[start:end]
        out[start:end][take] = routing[: end - start][take]
        if owner is not None:
            owner[start:end][take] = i
        free[start:end] = False
    return out


@dataclass
class PendingRouting:
    """A datum's routing before dispatch: ``(start, rows, sample_id, text, sha256)`` per matched sample with routing."""

    owner: "DatumRouting"
    registry: object
    n_rows: int
    samples: list[tuple[int, int, str, str, str | None]] = field(default_factory=list)
    # sample_id -> the sample's meta (job_id, index)
    meta: dict[str, dict] = field(default_factory=dict)
    # sample_id -> its completion rows [lo, hi): datum rows [start + P - 1, start + P + C - 1)
    completion: dict[str, tuple[int, int]] = field(default_factory=dict)
    # set by build: sample_id -> the datum rows replayed from that sample
    replayed_rows: dict[str, np.ndarray] | None = None

    def build(self) -> np.ndarray:
        pairs, ids = [], []
        for start, rows, sample_id, text, digest in self.samples:
            routing = self.owner.decode(self.registry, sample_id, text, rows, digest)
            if routing is not None:
                pairs.append((start, routing))
                ids.append(sample_id)
        owner = np.full(self.n_rows, -1, dtype=np.int64)
        out = routing_rows_for(pairs, self.n_rows, self.owner.shape, owner=owner)
        self.replayed_rows = {
            sample_id: rows for i, sample_id in enumerate(ids) if (rows := np.flatnonzero(owner == i)).size
        }
        return out

    def completion_rows(self) -> dict[str, np.ndarray]:
        """After build: per sample, the replayed rows it won that are its completion rows."""
        out = {}
        for sample_id, rows in (self.replayed_rows or {}).items():
            lo, hi = self.completion.get(sample_id, (0, 0))
            kept = rows[(rows >= lo) & (rows < hi)]
            if kept.size:
                out[sample_id] = kept
        return out


class DatumRouting:
    """The routing rows of a datum from its matched samples (``SampleRegistry`` keeps the transport text)."""

    def __init__(self, shape: RoutingShape, max_bytes: int = DEFAULT_MAX_BYTES) -> None:
        self.shape = shape
        self.max_bytes = max_bytes

    def decode(self, registry, sample_id: str, text: str, rows: int, digest: str | None = None) -> np.ndarray | None:
        exact = rows * self.shape.layers * self.shape.top_k
        try:
            routing = decode_routing(text, self.shape, rows, max_bytes=min(exact, self.max_bytes))
            if digest is not None and hashlib.sha256(routing.tobytes()).hexdigest() != digest:
                raise RoutingInvalid("routing does not match its routing_sha256")
            return routing
        except RoutingInvalid as error:
            # warned by whoever drops it from the registry: once per sample
            if registry.routing_text(sample_id) is not None:
                registry.drop_routing(sample_id)
                logger.warning("sample %s: routing dropped, its rows take the router's own choice (%s)",
                               sample_id, error)
            return None

    def pending(self, registry, matches, n_rows: int) -> PendingRouting:
        """At submit: the matched samples' transport texts only; nothing is decoded."""
        out = PendingRouting(self, registry, n_rows)
        for match in matches:
            text = registry.routing_text(match.sample_id)
            if text is not None:
                out.samples.append((match.start, match.rows, match.sample_id, text,
                                    registry.routing_digest(match.sample_id)))
                out.meta[match.sample_id] = match.meta
                out.completion[match.sample_id] = (match.target_start, match.target_start + match.length)
        return out

    def for_datum(self, registry, matches, n_rows: int) -> np.ndarray:
        return self.pending(registry, matches, n_rows).build()


def build_routing(value) -> np.ndarray:
    """A datum's ``rollout_routed_experts`` as the trainer takes it."""
    return value.build() if isinstance(value, PendingRouting) else value
