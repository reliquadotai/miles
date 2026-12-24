"""The samples miners drew for a tenant, found again in the tenant's training datums by content (Tinker mode).

The Tinker cookbook builds its datums itself (prompt tokens + sampled tokens, several turns for an episode) and
passes no sample id, so the gateway recognises the miners' samples by content:

* ``register`` keeps each returned sequence under (prompt length, prompt hash), with its completion and the draw key
  of every completion token;
* ``match`` hashes every prefix of a datum's token sequence (one rolling pass), looks each prefix length up, and keeps
  a hit when the tokens that follow equal a registered completion. Every registered prompt is a prefix of the datum
  (one turn: the prompt; an episode: the history up to that turn), so this finds every turn.

A matched span becomes drawn positions for the verification (``draw_mask`` 1, ``draw_keys`` the miner's); the rest of
the datum (prompt, observations, tokens the customer edited or brought) is trained as given and never paid. A hit is
confirmed on the exact prompt tokens (a second, independent hash), so a rolling-hash collision cannot pair a datum
with another prompt's sample. Entries expire after ``ttl_s`` and each tenant keeps at most ``max_per_tenant``.

On a routing base a sample also keeps its routing as the market's transport text (compressed); it is decoded when a
datum is built (``miles.tinker.routing``).
"""
from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

_MOD = (1 << 61) - 1
_BASE = 1_000_003


def _exact(tokens: Sequence[int]) -> bytes:
    return hashlib.blake2b(b"".join(int(t).to_bytes(4, "little") for t in tokens), digest_size=16).digest()


def prefix_hashes(tokens: Sequence[int]) -> list[int]:
    """``h[n]``: the rolling hash of ``tokens[:n]``, for n = 0..len(tokens)."""
    out = [0]
    h = 0
    for t in tokens:
        h = (h * _BASE + int(t) + 1) % _MOD
        out.append(h)
    return out


@dataclass
class Sample:
    sample_id: str
    prompt_exact: bytes
    completion: tuple[int, ...]
    draw_keys: tuple[int, ...]
    temperature: float = 1.0
    # who drew it and for which weights, for verdicts and pay
    meta: dict = field(default_factory=dict)
    created: float = 0.0
    # routing base: the transport text and its sha256; None when the sample has none
    routing: str | None = None
    routing_sha256: str | None = None
    # sha256 of each image its prompt showed, in order: a datum matches only with the same images there
    images: tuple[str, ...] = ()


@dataclass
class Match:
    sample_id: str
    # first target index of the span: target j predicts token j + 1 of the datum's sequence
    target_start: int
    length: int
    meta: dict
    # datum offset of the sample's first prompt token; the sample covers datum rows [start, start + rows)
    start: int = 0
    rows: int = 0


@dataclass
class DrawInputs:
    keys: list[int]
    mask: list[float]
    temperature: list[float]
    matches: list[Match]

    def __iter__(self):  # keys, mask, matches
        return iter((self.keys, self.mask, self.matches))


class SampleRegistry:
    def __init__(self, *, ttl_s: float = 3600.0, max_per_tenant: int = 200_000,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.ttl_s = ttl_s
        self.max_per_tenant = max_per_tenant
        self._clock = clock
        # tenant -> (prompt length, prompt rolling hash) -> samples; insertion order = age
        self._index: dict[str, dict[tuple[int, int], list[Sample]]] = {}
        self._order: dict[str, OrderedDict[str, tuple[int, int]]] = {}
        self._samples: dict[str, Sample] = {}

    def __len__(self) -> int:
        return len(self._samples)

    def register(self, tenant: str, sample_id: str, prompt: Sequence[int], completion: Sequence[int],
                 draw_keys: Sequence[int], meta: dict | None = None, *, temperature: float = 1.0,
                 routing: str | None = None, routing_sha256: str | None = None,
                 images: Sequence[str] = ()) -> None:
        if len(draw_keys) != len(completion):
            raise ValueError("one draw key per completion token")
        if not completion:
            return
        now = self._clock()
        self._expire(tenant, now)
        key = (len(prompt), prefix_hashes(prompt)[-1])
        sample = Sample(sample_id, _exact(prompt), tuple(int(t) for t in completion),
                        tuple(int(k) for k in draw_keys), float(temperature), dict(meta or {}), now,
                        routing, routing_sha256, tuple(images))
        self._index.setdefault(tenant, {}).setdefault(key, []).append(sample)
        self._order.setdefault(tenant, OrderedDict())[sample_id] = key
        self._samples[sample_id] = sample
        while len(self._order[tenant]) > self.max_per_tenant:
            self._drop(tenant, *self._order[tenant].popitem(last=False))

    def _drop(self, tenant: str, sample_id: str, key: tuple[int, int]) -> None:
        bucket = self._index[tenant].get(key, [])
        bucket[:] = [s for s in bucket if s.sample_id != sample_id]
        if not bucket:
            self._index[tenant].pop(key, None)
        self._samples.pop(sample_id, None)

    def _expire(self, tenant: str, now: float) -> None:
        order = self._order.get(tenant)
        while order:
            sample_id, key = next(iter(order.items()))
            sample = self._samples.get(sample_id)
            if sample is not None and now - sample.created < self.ttl_s:
                break
            order.popitem(last=False)
            self._drop(tenant, sample_id, key)

    def drop_tenant(self, tenant: str) -> None:
        for sample_id in self._order.pop(tenant, {}):
            self._samples.pop(sample_id, None)
        self._index.pop(tenant, None)

    def routing_text(self, sample_id: str) -> str | None:
        sample = self._samples.get(sample_id)
        return None if sample is None else sample.routing

    def routing_digest(self, sample_id: str) -> str | None:
        sample = self._samples.get(sample_id)
        return None if sample is None else sample.routing_sha256

    def drop_routing(self, sample_id: str) -> None:
        sample = self._samples.get(sample_id)
        if sample is not None:
            sample.routing = sample.routing_sha256 = None

    def match(self, tenant: str, tokens: Sequence[int], images: Sequence[str] = ()) -> list[Match]:
        """The registered samples inside ``tokens`` (the datum's full sequence: model input + last target).

        ``images``: the datum's image sha256s in order. Equal prompt tokens hold the same image runs, so a sample's
        images are the datum's first ones."""
        images = tuple(images)
        index = self._index.get(tenant)
        if not index:
            return []
        self._expire(tenant, self._clock())
        tokens = [int(t) for t in tokens]
        hashes = prefix_hashes(tokens)
        found, taken_until = [], 0
        for n in range(1, len(tokens)):
            bucket = index.get((n, hashes[n]))
            if not bucket or n < taken_until:
                continue
            exact = None
            for sample in bucket:
                end = n + len(sample.completion)
                if end > len(tokens) or tuple(tokens[n:end]) != sample.completion:
                    continue
                exact = exact if exact is not None else _exact(tokens[:n])
                if exact != sample.prompt_exact or images[: len(sample.images)] != sample.images:
                    continue
                # the registered prompt is the datum's prefix tokens[:n]: the sample starts at 0
                found.append(Match(sample.sample_id, n - 1, len(sample.completion), sample.meta,
                                   start=0, rows=n + len(sample.completion) - 1))
                taken_until = end
                break
        return found

    def draw_inputs(self, tenant: str, tokens: Sequence[int], images: Sequence[str] = ()) -> DrawInputs:
        """``draw_keys``, ``draw_mask`` and ``draw_temperature`` over the datum's targets (``len(tokens) - 1``),
        and the matches."""
        n_targets = max(len(tokens) - 1, 0)
        out = DrawInputs([0] * n_targets, [0.0] * n_targets, [1.0] * n_targets, self.match(tenant, tokens, images))
        for m in out.matches:
            sample = self._samples[m.sample_id]
            for i, key in enumerate(sample.draw_keys):
                out.keys[m.target_start + i] = key
                out.mask[m.target_start + i] = 1.0
                out.temperature[m.target_start + i] = sample.temperature
        return out
