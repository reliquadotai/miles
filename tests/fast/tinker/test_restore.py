"""A weights state missing from this pod's disk is fetched from the market's bucket, checked and committed."""

import logging
import os

import pytest
from tests.fast.tinker.harness import (
    MARKET_URL,
    CheckpointMarket,
    FakeBackend,
    make_config,
    weights_checkpoint_files,
)

from miles.tinker.core.types import UserInputError
from miles.tinker.mirror import CheckpointMirror
from miles.tinker.restore import CheckpointRestorer
from miles.tinker.runtime import resolve_adapter, resolve_checkpoint_files

PATH = "tinker://sess:train:0/weights/000010"
COMMIT = "0123456789abcdef"


def _restorer(tmp_path, market: CheckpointMarket) -> CheckpointRestorer:
    mirror = CheckpointMirror(MARKET_URL, "tok", task_id="task-1", http=market.client())
    return CheckpointRestorer(mirror, FakeBackend(), str(tmp_path), http=market.client())


def _market(tmp_path) -> CheckpointMarket:
    market = CheckpointMarket()
    market.put("sess:train:0", "weights", "000010", COMMIT, weights_checkpoint_files(make_config(tmp_path)))
    return market


def _root(tmp_path) -> str:
    return str(tmp_path / "sess:train:0" / "weights")


async def test_restore_installs_committed_dir(tmp_path, caplog):
    market = _market(tmp_path)
    with caplog.at_level(logging.INFO, logger="miles.tinker.restore"):
        assert await _restorer(tmp_path, market).restore("tenant", PATH) is True

    committed = resolve_adapter(_root(tmp_path), "000010", "tenant", "sess:train:0")
    assert committed is not None and committed["parametrization"]["lora_rank"] == 32
    assert os.path.isfile(os.path.join(committed["path"], "adapter_state", ".metadata"))
    assert resolve_checkpoint_files(_root(tmp_path), "000010", "tenant")["commit_id"] == COMMIT
    assert market.calls == [("reads", {"model_id": "sess..train..0", "kind": "weights", "name": "000010"})]
    assert f"restored {PATH} commit={COMMIT} sha256=" in caplog.text
    assert "sha256=adapter_model.safetensors:" in caplog.text
    assert os.listdir(tmp_path / ".restoring") == [], "the staging dir is removed"


async def test_restore_sha_mismatch_refused(tmp_path):
    market = _market(tmp_path)
    key = next(k for k in market.objects if k.endswith("adapter_model.safetensors"))
    market.objects[key] = b"x" + market.objects[key][1:]

    with pytest.raises(UserInputError, match="sha256"):
        await _restorer(tmp_path, market).restore("tenant", PATH)
    assert resolve_adapter(_root(tmp_path), "000010", "tenant", "sess:train:0") is None
    assert os.listdir(tmp_path / ".restoring") == [], "the staging dir is removed"


async def test_restore_noop_when_local(tmp_path):
    market = _market(tmp_path)
    restorer = _restorer(tmp_path, market)
    assert await restorer.restore("tenant", PATH) is True
    market.calls.clear()

    assert await restorer.restore("tenant", PATH) is False
    assert market.calls == []


async def test_restore_unknown_checkpoint(tmp_path):
    market = CheckpointMarket()
    assert await _restorer(tmp_path, market).restore("tenant", PATH) is False
    assert resolve_adapter(_root(tmp_path), "000010", "tenant", "sess:train:0") is None


async def test_restore_only_fetches_weights(tmp_path):
    market = _market(tmp_path)
    assert await _restorer(tmp_path, market).restore("tenant", PATH.replace("/weights/", "/sampler_weights/")) is False
    assert market.calls == []


async def test_restore_refuses_a_gateway_private_file(tmp_path):
    market = CheckpointMarket()
    files = weights_checkpoint_files(make_config(tmp_path)) | {"tenant.json": b'{"tenant_digest": "x"}'}
    market.put("sess:train:0", "weights", "000010", COMMIT, files)

    with pytest.raises(UserInputError):
        await _restorer(tmp_path, market).restore("tenant", PATH)
    assert resolve_adapter(_root(tmp_path), "000010", "tenant", "sess:train:0") is None
