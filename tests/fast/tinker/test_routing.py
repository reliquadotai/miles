"""Tinker mode on a routing base: the routing format, and a datum's routing rows from its matched samples."""

import base64
import hashlib
import zlib

import numpy as np
import pytest

from miles.tinker.core.sample_registry import SampleRegistry
from miles.tinker.routing import (
    DatumRouting,
    RoutingInvalid,
    RoutingShape,
    decode_routing,
    encode_routing,
    parse_routing_shape,
)
from miles.utils.replay_base import NATURAL

SHAPE = RoutingShape(layers=40, top_k=8, experts=256)
# shared with Catalyst tests/unit/test_moe_routing.py::test_cross_repo_vector
CROSS_REPO_SHA256 = "873b1f1ca48ba48ade5a49ec544346a512443883d5b603dbfa6d653515a6deb6"


def _canonical(rows: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([[np.sort(rng.choice(256, 8, replace=False)) for _ in range(40)] for _ in range(rows)],
                    dtype=np.uint8)


def test_decode_matches_catalyst_vector():
    blob = _canonical(3, 20261218)
    assert hashlib.sha256(blob.tobytes()).hexdigest() == CROSS_REPO_SHA256
    decoded = decode_routing(encode_routing(blob.tobytes()), SHAPE, 3, max_bytes=1 << 20)
    assert decoded.dtype == np.uint8 and decoded.shape == (3, 40, 8)
    assert np.array_equal(decoded, blob)


def test_decode_refuses_bad_blobs():
    blob = _canonical(3, 1)
    with pytest.raises(RoutingInvalid, match="rows"):
        decode_routing(encode_routing(blob.tobytes()), SHAPE, 4, max_bytes=1 << 20)
    small = RoutingShape(layers=40, top_k=8, experts=200)
    high = blob.copy()
    high[0, 0, -1] = 255
    with pytest.raises(RoutingInvalid, match="range"):
        decode_routing(encode_routing(high.tobytes()), small, 3, max_bytes=1 << 20)
    dup = blob.copy()
    dup[1, 2, 1] = dup[1, 2, 0]
    with pytest.raises(RoutingInvalid, match="duplicate"):
        decode_routing(encode_routing(dup.tobytes()), SHAPE, 3, max_bytes=1 << 20)
    unsorted = blob.copy()
    unsorted[2, 3] = unsorted[2, 3][::-1]
    # as the market: an unsorted (row, layer) is accepted and returned sorted
    assert np.array_equal(decode_routing(encode_routing(unsorted.tobytes()), SHAPE, 3, max_bytes=1 << 20), blob)
    unsorted_dup = dup.copy()
    unsorted_dup[1, 2] = unsorted_dup[1, 2][::-1]
    with pytest.raises(RoutingInvalid, match="duplicate"):
        decode_routing(encode_routing(unsorted_dup.tobytes()), SHAPE, 3, max_bytes=1 << 20)
    with pytest.raises(RoutingInvalid, match="larger"):
        decode_routing(encode_routing(blob.tobytes()), SHAPE, 3, max_bytes=blob.size - 1)
    with pytest.raises(RoutingInvalid, match="undecodable"):
        decode_routing("not base64!", SHAPE, 3, max_bytes=1 << 20)
    with pytest.raises(RoutingInvalid, match="undecodable"):
        decode_routing(base64.b64encode(b"not zlib").decode(), SHAPE, 3, max_bytes=1 << 20)
    assert zlib.decompress(base64.b64decode(encode_routing(blob.tobytes()))) == blob.tobytes()


def test_parse_routing_shape():
    assert parse_routing_shape("40,8,256") == SHAPE
    for bad in ("40,8", "40,8,300", "0,8,256", "40,9,8", "a,b,c"):
        with pytest.raises(ValueError):
            parse_routing_shape(bad)


def _register(registry, prompt, completion, routing):
    sample_id = f"s{len(registry)}"
    registry.register("t", sample_id, prompt, completion, [1] * len(completion),
                      routing=None if routing is None else encode_routing(routing.tobytes()),
                      routing_sha256=None if routing is None else hashlib.sha256(routing.tobytes()).hexdigest())
    return sample_id


def _datum_rows(registry, tokens):
    return DatumRouting(SHAPE).for_datum(registry, registry.match("t", tokens), len(tokens) - 1)


def test_datum_without_sample_gets_natural_rows():
    rows = _datum_rows(SampleRegistry(), list(range(10, 22)))
    assert rows.shape == (11, 40, 8) and rows.dtype == np.int32
    assert (rows == NATURAL).all()


def test_single_sample_rows_land_at_offset():
    registry = SampleRegistry()
    routing = _canonical(8, 2)
    _register(registry, [1, 2, 3, 4, 5], [6, 7, 8, 9], routing)
    tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 30, 31, 32]
    [match] = registry.match("t", tokens)
    assert (match.start, match.rows) == (0, 8)
    rows = _datum_rows(registry, tokens)
    assert rows.shape == (11, 40, 8)
    assert np.array_equal(rows[:8], routing)
    assert (rows[8:] == NATURAL).all()


def test_two_samples_earliest_covering_wins():
    registry = SampleRegistry()
    a, b = _canonical(6, 3), _canonical(11, 4)
    _register(registry, [1, 2, 3, 4], [5, 6, 7], a)
    _register(registry, [1, 2, 3, 4, 5, 6, 7, 40, 41], [8, 9, 10], b)
    tokens = [1, 2, 3, 4, 5, 6, 7, 40, 41, 8, 9, 10]
    assert [(m.start, m.rows) for m in registry.match("t", tokens)] == [(0, 6), (0, 11)]
    rows = _datum_rows(registry, tokens)
    assert np.array_equal(rows[:6], a)
    assert np.array_equal(rows[6:], b[6:])


def test_a_sample_without_routing_leaves_its_rows_natural():
    registry = SampleRegistry()
    _register(registry, [1, 2, 3], [4, 5], None)
    rows = _datum_rows(registry, [1, 2, 3, 4, 5])
    assert (rows == NATURAL).all()


def test_a_long_sample_decodes_at_its_exact_size():
    rows = 40_000
    blob = (np.arange(8, dtype=np.uint8) * 32 + (np.arange(rows * 40) % 32).astype(np.uint8)[:, None])
    blob = blob.reshape(rows, 40, 8)
    assert blob.nbytes > 8 * 1024 * 1024
    registry = SampleRegistry()
    registry.register("t", "long", [1], [2], [9], routing=encode_routing(blob.tobytes()),
                      routing_sha256=hashlib.sha256(blob.tobytes()).hexdigest())
    decoded = DatumRouting(SHAPE).decode(registry, "long", registry.routing_text("long"), rows,
                                         registry.routing_digest("long"))
    assert decoded is not None and np.array_equal(decoded, blob)


def test_a_routing_that_misses_its_sha256_is_dropped(caplog):
    registry = SampleRegistry()
    routing = _canonical(4, 5)
    registry.register("t", "s0", [1, 2], [3, 4, 5], [1, 1, 1], routing=encode_routing(routing.tobytes()),
                      routing_sha256="0" * 64)
    with caplog.at_level("WARNING", logger="miles.tinker.routing"):
        for _ in range(2):
            assert (_datum_rows(registry, [1, 2, 3, 4, 5]) == NATURAL).all()
    assert len(caplog.records) == 1 and "routing_sha256" in caplog.records[0].getMessage()
    assert registry.routing_text("s0") is None
