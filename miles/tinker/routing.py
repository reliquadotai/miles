"""Tinker mode on a routing base: each miner sample's routing, and the routing rows of a training datum.

Canonical routing: uint8, C order, shape (rows, layers, top_k), experts sorted ascending within each (row, layer),
rows = prompt length + completion length - 1. Transport: base64 of zlib level 6 of the canonical bytes. The same
rules as the market's ``reliquary.moe.routing``.

The sample registry keeps each sample's transport text; it is decoded only when a datum is built. A sample matched
at datum offset ``start`` covers datum rows ``[start, start + rows)``; rows no sample covers stay ``NATURAL``.
"""
from __future__ import annotations

import base64
import binascii
import logging
import zlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from miles.utils.replay_base import NATURAL

logger = logging.getLogger(__name__)

DEFAULT_MAX_BYTES = 8 * 1024 * 1024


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
    if shape.top_k > 1:
        step = arr[..., 1:].astype(np.int16) - arr[..., :-1]
        if (step == 0).any():
            raise RoutingInvalid("duplicate expert within a layer")
        if (step < 0).any():
            raise RoutingInvalid("experts not sorted within a layer")
    return arr


def routing_rows_for(matches: Sequence[tuple[int, np.ndarray]], n_rows: int, shape: RoutingShape) -> np.ndarray:
    """int32 ``(n_rows, layers, top_k)`` from ``(start, routing)`` pairs; by start, a row keeps the first routing
    that covers it; ``NATURAL`` where none does."""
    out = np.full((n_rows, shape.layers, shape.top_k), NATURAL, dtype=np.int32)
    free = np.ones(n_rows, dtype=bool)
    for start, routing in sorted(matches, key=lambda m: m[0]):
        end = min(start + len(routing), n_rows)
        if end <= start:
            continue
        take = free[start:end]
        out[start:end][take] = routing[: end - start][take]
        free[start:end] = False
    return out


class DatumRouting:
    """The routing rows of a datum from its matched samples (``SampleRegistry`` keeps the transport text)."""

    def __init__(self, shape: RoutingShape, max_bytes: int = DEFAULT_MAX_BYTES) -> None:
        self.shape = shape
        self.max_bytes = max_bytes

    def sample_routing(self, registry, match) -> np.ndarray | None:
        text = registry.routing_text(match.sample_id)
        if text is None:
            return None
        try:
            return decode_routing(text, self.shape, match.rows, max_bytes=self.max_bytes)
        except RoutingInvalid as error:
            # dropped from the registry, so one warning per sample
            registry.drop_routing(match.sample_id)
            logger.warning("sample %s: routing dropped, its rows take the router's own choice (%s)",
                           match.sample_id, error)
            return None

    def for_datum(self, registry, matches, n_rows: int) -> np.ndarray:
        pairs = []
        for match in matches:
            routing = self.sample_routing(registry, match)
            if routing is not None:
                pairs.append((match.start, routing))
        return routing_rows_for(pairs, n_rows, self.shape)
