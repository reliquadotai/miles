"""HTTP responses preserve the SDK conversation and retry/error contract."""

import asyncio
import base64
import json

import httpx
import pytest
from tests.fast.tinker.harness import ADAM

from miles.tinker.core.types import UserInputError
from miles.tinker.server.app import build_app
from miles.tinker.server.encoding import TINKER_SDK_VERSION


@pytest.fixture
async def client(service):
    transport = httpx.ASGITransport(app=build_app(service))
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as http:
        http.service = service
        yield http


def _headers(tenant: str = "tenant-a") -> dict:
    return {"X-API-Key": tenant}


async def _poll(client, request_id: str, tenant: str = "tenant-a") -> dict:
    for _ in range(400):
        response = await client.post(
            "/api/v1/retrieve_future", json={"request_id": request_id}, headers=_headers(tenant)
        )
        body = response.json()
        if body.get("type") != "try_again":
            return body
        await asyncio.sleep(0.005)
    raise AssertionError(f"{request_id} never settled")


async def _model_body(client, tenant: str = "tenant-a", **extra) -> dict:
    session = (await client.post("/api/v1/create_session", json={}, headers=_headers(tenant))).json()
    return {"base_model": "base", "session_id": session["session_id"], "model_seq_id": 1, **extra}


def _fb_body(model_id: str, seq_id: int) -> dict:
    return {
        "model_id": model_id,
        "seq_id": seq_id,
        "forward_backward_input": {
            "data": [
                {
                    "model_input": {"chunks": [{"type": "encoded_text", "tokens": [1, 2, 3]}]},
                    "loss_fn_inputs": {"target_tokens": [2, 3, 4], "weights": [1.0, 1.0, 1.0]},
                }
            ],
            "loss_fn": "cross_entropy",
        },
    }


async def test_the_training_conversation(client):
    session = await client.post("/api/v1/create_session", json={}, headers=_headers())
    assert session.json()["session_id"].startswith("session-")

    body = {"base_model": "base", "session_id": session.json()["session_id"], "model_seq_id": 1}
    created = (await client.post("/api/v1/create_model", json=body, headers=_headers())).json()
    assert (await _poll(client, created["request_id"]))["type"] == "create_model"
    model_id = created["model_id"]

    info = (await client.post("/api/v1/get_info", json={"model_id": model_id}, headers=_headers())).json()
    assert info["model_data"]["model_name"] == "base"

    fb = (await client.post("/api/v1/forward_backward", json=_fb_body(model_id, 1), headers=_headers())).json()
    fb_result = await _poll(client, fb["request_id"])
    assert len(fb_result["loss_fn_outputs"][0]["logprobs"]["data"]) == 3

    optim = (
        await client.post(
            "/api/v1/optim_step",
            json={"model_id": model_id, "seq_id": 2, "adam_params": dict(ADAM)},
            headers=_headers(),
        )
    ).json()
    optim_result = await _poll(client, optim["request_id"])
    assert "grad_norm" in optim_result["metrics"]

    sampler = (
        await client.post(
            "/api/v1/save_weights_for_sampler", json={"model_id": model_id, "seq_id": 3}, headers=_headers()
        )
    ).json()
    sampler_path = (await _poll(client, sampler["request_id"]))["path"]

    sample = (
        await client.post(
            "/api/v1/asample",
            json={
                "model_path": sampler_path,
                "num_samples": 2,
                "prompt": {"chunks": [{"type": "encoded_text", "tokens": [1]}]},
                "sampling_params": {"max_tokens": 4},
            },
            headers=_headers(),
        )
    ).json()
    assert len(sample["sample_sequence_ids"]) == 2, "asample must answer an UntypedAPIFuture"
    assert len((await _poll(client, sample["request_id"]))["sequences"]) == 2


async def test_bad_input_answers_400(client):
    body = _fb_body("model-missing", 1)
    body["forward_backward_input"]["data"][0]["loss_fn_inputs"]["target_tokens"] = [9, 9]
    response = await client.post("/api/v1/forward_backward", json=body, headers=_headers())
    assert response.status_code == 400


async def test_a_foreign_future_answers_403(client):
    created = (
        await client.post("/api/v1/create_model", json=await _model_body(client), headers=_headers("tenant-a"))
    ).json()
    response = await client.post(
        "/api/v1/retrieve_future", json={"request_id": created["request_id"]}, headers=_headers("tenant-b")
    )
    assert response.status_code == 403


async def test_an_unknown_future_answers_410(client):
    response = await client.post("/api/v1/retrieve_future", json={"request_id": "req-gone"}, headers=_headers())
    assert response.status_code == 410


async def test_a_failed_future_reports_the_category(client):
    body = await _model_body(client)
    client.service.backend.fail_next = {"error": "boom"}
    created = (await client.post("/api/v1/create_model", json=body, headers=_headers())).json()
    body = await _poll(client, created["request_id"])
    assert (body["category"], "boom" in body["error"]) == ("server", True)


async def test_capabilities_and_telemetry_shapes(client):
    capabilities = (await client.get("/api/v1/get_server_capabilities")).json()
    assert capabilities["supported_models"][0]["model_name"] == "base"
    assert (await client.post("/api/v1/telemetry", json={})).json() == {"status": "accepted"}


async def test_only_the_served_sdk_versions_connect(client):
    accepted = await client.post("/api/v1/client/config", json={"sdk_version": TINKER_SDK_VERSION})
    assert accepted.json() == {}
    # 0.36.0 still connects: Reliquary's trainers drive the gateway with it
    assert (await client.post("/api/v1/client/config", json={"sdk_version": "0.36.0"})).json() == {}
    rejected = await client.post("/api/v1/client/config", json={"sdk_version": "0.26.2"})
    assert rejected.status_code == 400
    assert f"client is 0.26.2, this gateway serves the tinker=={TINKER_SDK_VERSION}" in rejected.json()["error"]
    assert (await client.post("/api/v1/client/config", json={})).status_code == 400
    assert (await client.post("/api/v1/client/config", content=b"")).status_code == 400
    newer = await client.post("/api/v1/client/config", json={"sdk_version": "0.37.0", "new_field": 1})
    assert "client is 0.37.0" in newer.json()["error"]


async def test_a_request_without_an_api_key_is_rejected(client):
    response = await client.post("/api/v1/create_session", json={})
    assert response.status_code == 400
    assert "X-API-Key" in response.json()["error"]


async def test_a_bearer_authorization_still_authenticates(client):
    response = await client.post("/api/v1/create_session", json={}, headers={"Authorization": "Bearer tenant-b"})
    assert response.status_code == 200


async def test_weights_info_answers_the_sdk_resume_probe(client):
    created = (
        await client.post(
            "/api/v1/create_model",
            json=await _model_body(client, lora_config={"rank": 8}),
            headers=_headers(),
        )
    ).json()
    await _poll(client, created["request_id"])
    saved = (
        await client.post(
            "/api/v1/save_weights",
            json={"model_id": created["model_id"], "seq_id": 1, "path": "ck", "overwrite": False},
            headers=_headers(),
        )
    ).json()
    path = (await _poll(client, saved["request_id"]))["path"]
    info = (await client.post("/api/v1/weights_info", json={"tinker_path": path}, headers=_headers())).json()
    assert (info["base_model"], info["is_lora"], info["lora_rank"]) == ("base", True, 8)


async def _saved_checkpoint(client, rank: int = 8) -> str:
    created = (
        await client.post(
            "/api/v1/create_model", json=await _model_body(client, lora_config={"rank": rank}), headers=_headers()
        )
    ).json()
    await _poll(client, created["request_id"])
    saved = (
        await client.post(
            "/api/v1/save_weights",
            json={"model_id": created["model_id"], "seq_id": 1, "path": "ck", "overwrite": False},
            headers=_headers(),
        )
    ).json()
    return (await _poll(client, saved["request_id"]))["path"]


async def test_sdk_042_creates_a_model_by_loading_a_checkpoint(client):
    """SDK 0.42: the load is the model's first request; the model takes the id the SDK derives."""
    path = await _saved_checkpoint(client, rank=8)
    session_id = (await client.post("/api/v1/create_session", json={}, headers=_headers())).json()["session_id"]
    body = {"session_id": session_id, "model_seq_id": 0, "path": path, "optimizer": True, "type": "load_weights"}
    loaded = (await client.post("/api/v1/load_weights", json=body, headers=_headers())).json()
    assert loaded["model_id"] == f"{session_id}:train:0"
    result = await _poll(client, loaded["request_id"])
    assert result == {"type": "load_weights", "model_id": f"{session_id}:train:0", "path": path}
    record = client.service.models[loaded["model_id"]]
    assert record.lora_rank == 8, "the model takes the checkpoint's rank"
    assert client.service.backend.named("load_slot")[-1]["source"]["load_optimizer"] is True

    # a retried load is the same model; then the model trains and saves under its derived id
    again = (await client.post("/api/v1/load_weights", json=body, headers=_headers())).json()
    assert again["model_id"] == loaded["model_id"]
    fb = (
        await client.post("/api/v1/forward_backward", json=_fb_body(loaded["model_id"], 1), headers=_headers())
    ).json()
    assert "loss_fn_outputs" in await _poll(client, fb["request_id"])
    saved = (
        await client.post(
            "/api/v1/save_weights",
            json={"model_id": loaded["model_id"], "seq_id": 2, "path": "next", "overwrite": False},
            headers=_headers(),
        )
    ).json()
    assert (await _poll(client, saved["request_id"]))["path"] == f"tinker://{loaded['model_id']}/weights/next"


async def test_create_via_load_accepts_the_cookbook_user_metadata(client):
    """tinker_cookbook resumes with the ServiceClient's recipe metadata on the load; create_model ignores it too."""
    path = await _saved_checkpoint(client, rank=8)
    session_id = (await client.post("/api/v1/create_session", json={}, headers=_headers())).json()["session_id"]
    body = {"session_id": session_id, "model_seq_id": 0, "path": path, "optimizer": True, "type": "load_weights",
            "user_metadata": {"recipe": "reliquary-lora-rl"}}
    loaded = await client.post("/api/v1/load_weights", json=body, headers=_headers())
    assert loaded.status_code == 200, loaded.text
    result = await _poll(client, loaded.json()["request_id"])
    assert result["model_id"] == f"{session_id}:train:0"


async def test_a_create_via_load_of_a_foreign_or_sampler_checkpoint_is_refused(client):
    path = await _saved_checkpoint(client)
    session_b = (await client.post("/api/v1/create_session", json={}, headers=_headers("tenant-b"))).json()
    body = {"session_id": session_b["session_id"], "model_seq_id": 0, "path": path, "optimizer": False}
    foreign = await client.post("/api/v1/load_weights", json=body, headers=_headers("tenant-b"))
    assert foreign.status_code in (400, 403)
    session_a = (await client.post("/api/v1/create_session", json={}, headers=_headers())).json()["session_id"]
    sampler = path.replace("/weights/", "/sampler_weights/")
    body = {"session_id": session_a, "model_seq_id": 0, "path": sampler, "optimizer": False}
    refused = await client.post("/api/v1/load_weights", json=body, headers=_headers())
    assert refused.status_code == 400 and "save_state checkpoint" in refused.json()["error"]
    assert not any(":train:" in model_id for model_id in client.service.models), "a refused load holds no slot"


async def test_sdk_036_still_loads_into_a_created_model(client):
    path = await _saved_checkpoint(client, rank=8)
    created = (
        await client.post(
            "/api/v1/create_model", json=await _model_body(client, lora_config={"rank": 8}), headers=_headers()
        )
    ).json()
    await _poll(client, created["request_id"])
    body = {"model_id": created["model_id"], "seq_id": 1, "path": path, "optimizer": False, "type": "load_weights"}
    loaded = (await client.post("/api/v1/load_weights", json=body, headers=_headers())).json()
    assert loaded["model_id"] == created["model_id"]
    assert (await _poll(client, loaded["request_id"])) == {"type": "load_weights"}


async def test_retrieve_long_polls_until_settlement(client):
    future = client.service.futures.create("model", "tenant-a")
    poll = asyncio.create_task(
        client.post("/api/v1/retrieve_future", json={"request_id": future.request_id}, headers=_headers())
    )
    await asyncio.sleep(0.05)
    assert not poll.done(), "a pending future must hold the poll open instead of answering try_again"
    client.service.futures.resolve(future.request_id, {"op": "optim_step", "metrics": {"grad_norm": 1.0}})
    response = await asyncio.wait_for(poll, timeout=2)
    assert response.json() == {"type": "optim_step", "metrics": {"grad_norm": 1.0}}


async def test_sdk_close_frees_the_slot_without_waiting_for_the_lease(client):
    """SDK ServiceClient.close(status) POSTs this body and expects 204; the lease sweep must not be needed."""
    body = await _model_body(client)
    session_id = body["session_id"]
    created = (await client.post("/api/v1/create_model", json=body, headers=_headers())).json()
    await _poll(client, created["request_id"])
    model_id = created["model_id"]
    slot = client.service.models[model_id].slot
    sampler = (
        await client.post(
            "/api/v1/create_sampling_session",
            json={"session_id": session_id, "sampling_session_seq_id": 0, "base_model": "base"},
            headers=_headers(),
        )
    ).json()["sampling_session_id"]

    finished = await client.post(
        f"/api/v1/sessions/{session_id}/finish",
        json={"reason": {"type": "success"}, "detail": None},
        headers=_headers(),
    )

    assert finished.status_code == 204
    assert slot in client.service.free_slots
    assert client.service.backend.named("unload_slot") == [{"slot": slot}]
    assert (await client.get(f"/api/v1/samplers/{sampler}", headers=_headers())).status_code == 400
    info = await client.post("/api/v1/get_info", json={"model_id": model_id}, headers=_headers())
    assert "session finished (success)" in info.json()["error"]


async def test_finishing_another_tenants_session_is_refused(client):
    session_id = (await _model_body(client))["session_id"]

    finished = await client.post(
        f"/api/v1/sessions/{session_id}/finish",
        json={"reason": {"type": "success"}, "detail": None},
        headers=_headers("tenant-b"),
    )

    assert finished.status_code == 400
    assert session_id in client.service.sessions


async def test_a_retried_finish_is_accepted_and_a_finish_after_lease_expiry_is_refused(client):
    """SDK close() retries on timeouts, so a repeat finish must not fail; a lost lease must not pass silently."""
    finish_body = {"reason": {"type": "success"}, "detail": None}
    finished = (await _model_body(client))["session_id"]
    expired = (await _model_body(client))["session_id"]
    await client.post(f"/api/v1/sessions/{finished}/finish", json=finish_body, headers=_headers())
    client.service.sessions[expired].last_heartbeat -= client.service.config.lease_timeout_s + 1
    await client.service._expire_sessions()

    retried = await client.post(f"/api/v1/sessions/{finished}/finish", json=finish_body, headers=_headers())
    foreign = await client.post(f"/api/v1/sessions/{finished}/finish", json=finish_body, headers=_headers("tenant-b"))
    late = await client.post(f"/api/v1/sessions/{expired}/finish", json=finish_body, headers=_headers())

    assert retried.status_code == 204
    assert foreign.status_code == 400
    assert late.status_code == 410


async def test_a_finished_session_is_remembered_for_one_lease(client):
    """A retried finish within a lease is accepted; once the record ages out the session is unknown."""
    finish_body = {"reason": {"type": "success"}, "detail": None}
    aged = (await _model_body(client))["session_id"]
    fresh = (await _model_body(client))["session_id"]
    for session_id in (aged, fresh):
        await client.post(f"/api/v1/sessions/{session_id}/finish", json=finish_body, headers=_headers())
    service = client.service
    service._ended_sessions[aged] = service._ended_sessions[aged]._replace(
        ended_at=service._ended_sessions[aged].ended_at - service.config.lease_timeout_s
    )
    await service._expire_sessions()

    aged_retry = await client.post(f"/api/v1/sessions/{aged}/finish", json=finish_body, headers=_headers())
    fresh_retry = await client.post(f"/api/v1/sessions/{fresh}/finish", json=finish_body, headers=_headers())

    assert aged_retry.status_code == 400
    assert fresh_retry.status_code == 204


async def test_a_finish_retried_past_a_short_lease_is_still_accepted(client):
    """The SDK retries finish for 300 s, so a lease shorter than that must not turn a retry into a 400."""
    finish_body = {"reason": {"type": "success"}, "detail": None}
    session_id = (await _model_body(client))["session_id"]
    await client.post(f"/api/v1/sessions/{session_id}/finish", json=finish_body, headers=_headers())
    service = client.service
    service.config.lease_timeout_s = 10.0
    service._ended_sessions[session_id] = service._ended_sessions[session_id]._replace(
        ended_at=service._ended_sessions[session_id].ended_at - 11.0
    )
    await service._expire_sessions()

    retried = await client.post(f"/api/v1/sessions/{session_id}/finish", json=finish_body, headers=_headers())

    assert retried.status_code == 204


async def test_external_weights_download_ttl_and_delete_over_http(client):
    """The SDK's export -> get_external_weights_urls -> download (no credentials) -> set ttl -> delete flow."""
    created = (
        await client.post(
            "/api/v1/create_model", json=await _model_body(client, lora_config={"rank": 8}), headers=_headers()
        )
    ).json()
    await _poll(client, created["request_id"])
    model_id = created["model_id"]
    saved = (
        await client.post(
            "/api/v1/save_weights_external",
            json={"model_id": model_id, "seq_id": 1, "path": "export", "ttl_seconds": 7200},
            headers=_headers(),
        )
    ).json()
    result = await _poll(client, saved["request_id"])
    assert (
        result["type"] == "save_weights_external" and result["path"] == f"tinker://{model_id}/external_weights/export"
    )

    checkpoint = f"/api/v1/training_runs/{model_id}/checkpoints/external_weights/export"
    urls = (await client.get(f"{checkpoint}/external_weights_urls", headers=_headers())).json()
    assert sorted(urls["urls"]) == ["adapter_config.json", "adapter_model.safetensors"] and urls["expires"]
    download = await client.get(urls["urls"]["adapter_config.json"])
    assert download.status_code == 200 and int(download.headers["content-length"]) == len(download.content)
    assert json.loads(download.content)["r"] == 8
    assert (await client.get(f"{checkpoint}/external_weights_urls", headers=_headers("tenant-b"))).status_code == 403

    assert (await client.put(f"{checkpoint}/ttl", json={"ttl_seconds": None}, headers=_headers())).status_code == 200
    assert (await client.put(f"{checkpoint}/ttl", json={"ttl_seconds": 5}, headers=_headers())).status_code == 400
    assert (await client.delete(checkpoint, headers=_headers())).status_code == 200
    assert (await client.get(urls["urls"]["adapter_config.json"])).status_code == 404
    assert (await client.delete(checkpoint, headers=_headers())).status_code == 404


@pytest.mark.parametrize("public_url", ["https://gw.example.com/tinker", "https://gw.example.com/tinker/"])
async def test_download_urls_use_the_operator_set_public_url(client, public_url):
    """Behind a TLS or path-prefix ingress, the URL a request arrived at is not the one clients reach."""
    client.service.config.public_url = public_url
    created = (
        await client.post(
            "/api/v1/create_model", json=await _model_body(client, lora_config={"rank": 8}), headers=_headers()
        )
    ).json()
    await _poll(client, created["request_id"])
    model_id = created["model_id"]
    saved = (
        await client.post(
            "/api/v1/save_weights_external",
            json={"model_id": model_id, "seq_id": 1, "path": "export", "ttl_seconds": None},
            headers=_headers(),
        )
    ).json()
    await _poll(client, saved["request_id"])
    checkpoint = f"/api/v1/training_runs/{model_id}/checkpoints/external_weights/export"
    urls = (await client.get(f"{checkpoint}/external_weights_urls", headers=_headers())).json()["urls"]
    assert all(url.startswith("https://gw.example.com/tinker/api/v1/external_weights/") for url in urls.values())


async def test_a_file_deleted_between_resolve_and_open_is_a_404(client, service, monkeypatch, tmp_path):
    async def download_path(token, filename):
        return str(tmp_path / "deleted")

    monkeypatch.setattr(service, "download_path", download_path)
    assert (await client.get("/api/v1/external_weights/token/adapter_config.json")).status_code == 404


async def test_a_public_gateway_serves_its_customers_keys_only(service):
    import hashlib

    allowed = frozenset({hashlib.sha256(b"customer-key").hexdigest()})
    transport = httpx.ASGITransport(app=build_app(service, allowed_keys=allowed))
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as http:
        assert (await http.post("/api/v1/create_session", json={}, headers=_headers("customer-key"))).status_code == 200
        refused = await http.post("/api/v1/create_session", json={}, headers=_headers("someone-else"))
        assert refused.status_code == 403 and "unknown API key" in refused.json()["error"]


def test_the_allow_list_is_read_from_the_environment():
    from miles.tinker.server.app import allowed_key_digests

    assert allowed_key_digests({}) is None
    assert allowed_key_digests({"RELIQUARY_TINKER_API_KEY_SHA256S": "AB, cd ,"}) == frozenset({"ab", "cd"})


@pytest.mark.parametrize(("code", "status"), [(None, 503), ("scope", 403), ("size", 413), ("closed", 409), ("missing", 409), ("conflict", 409), ("invalid", 409), ("limit", 409)])
async def test_a_mirror_failure_maps_to_its_status(client, service, monkeypatch, code, status):
    from miles.tinker.core.types import MirrorError

    async def refused(*args):
        raise MirrorError("market said no", code=code)

    monkeypatch.setattr(service, "delete_checkpoint", refused)
    reply = await client.delete("/api/v1/training_runs/m/checkpoints/weights/x", headers=_headers())
    assert reply.status_code == status and "said no" in reply.json()["error"]


@pytest.fixture
async def fresh_gateway(tmp_path):
    """A gateway on an empty checkpoint root, whose market indexes ``tinker://sess:train:0/weights/000010``."""
    from contextlib import suppress

    from tests.fast.tinker.harness import CheckpointMarket, make_config, make_restoring_service, weights_checkpoint_files

    market = CheckpointMarket()
    market.put("sess:train:0", "weights", "000010", "0123456789abcdef", weights_checkpoint_files(make_config(tmp_path)))
    service = make_restoring_service(tmp_path / "fresh", market)
    run_task = asyncio.create_task(service.run())
    transport = httpx.ASGITransport(app=build_app(service))
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as http:
            http.service = service
            yield http
    finally:
        run_task.cancel()
        with suppress(asyncio.CancelledError):
            await run_task


RESTORED_PATH = "tinker://sess:train:0/weights/000010"


async def test_create_via_load_on_fresh_gateway_fetches_from_market(fresh_gateway, caplog):
    import logging

    session_id = (await fresh_gateway.post("/api/v1/create_session", json={}, headers=_headers())).json()["session_id"]
    body = {"session_id": session_id, "model_seq_id": 0, "path": RESTORED_PATH, "optimizer": True, "type": "load_weights"}
    with caplog.at_level(logging.INFO, logger="miles.tinker"):
        loaded = (await fresh_gateway.post("/api/v1/load_weights", json=body, headers=_headers())).json()
        result = await _poll(fresh_gateway, loaded["request_id"])
    assert result == {"type": "load_weights", "model_id": f"{session_id}:train:0", "path": RESTORED_PATH}
    assert fresh_gateway.service.models[loaded["model_id"]].lora_rank == 32
    assert fresh_gateway.service.backend.named("load_slot")[-1]["source"]["load_optimizer"] is True
    assert f"restored {RESTORED_PATH} commit=0123456789abcdef sha256=" in caplog.text
    assert f"load_state {RESTORED_PATH} load_optimizer=True" in caplog.text


async def test_weights_info_fetches_first(fresh_gateway):
    reply = await fresh_gateway.post("/api/v1/weights_info", json={"tinker_path": RESTORED_PATH}, headers=_headers())
    assert reply.status_code == 200, reply.text
    assert reply.json()["lora_rank"] == 32


def _image_fb_body(model_id: str, seq_id: int) -> dict:
    image = {"type": "image", "data": base64.b64encode(b"PNG").decode(), "format": "png", "expected_tokens": 2}
    chunks = [{"type": "encoded_text", "tokens": [1]}, image, {"type": "encoded_text", "tokens": [4]}]
    return {
        "model_id": model_id,
        "seq_id": seq_id,
        "forward_backward_input": {
            "data": [
                {
                    "model_input": {"chunks": chunks},
                    "loss_fn_inputs": {"target_tokens": [5, 5, 4, 6], "weights": [1.0] * 4},
                }
            ],
            "loss_fn": "cross_entropy",
        },
    }


class _MarkingVision:
    """Stands in for VisionPreprocessor: pads with 9, or refuses."""

    def __init__(self, error: str | None = None):
        self.error = error

    def attach(self, payload: dict) -> None:
        if self.error:
            raise UserInputError(self.error)
        for datum in payload["datums"]:
            for image in datum.pop("images", []):
                datum["tokens"][image["offset"] : image["offset"] + image["length"]] = [9] * image["length"]
                datum["vision"] = {"image_spans": [(image["offset"], image["length"])]}


async def _vision_client(service, vision):
    transport = httpx.ASGITransport(app=build_app(service, vision=vision))
    return httpx.AsyncClient(transport=transport, base_url="http://gateway")


async def _created(client) -> str:
    created = (await client.post("/api/v1/create_model", json=await _model_body(client), headers=_headers())).json()
    assert (await _poll(client, created["request_id"]))["type"] == "create_model"
    return created["model_id"]


async def test_a_text_only_gateway_refuses_image_datums(client):
    model_id = await _created(client)
    fb = (await client.post("/api/v1/forward_backward", json=_image_fb_body(model_id, 1), headers=_headers())).json()
    result = await _poll(client, fb["request_id"])
    assert result["category"] == "user" and "this gateway trains no images" in result["error"]
    assert client.service.backend.named("forward_backward") == []


async def test_a_vision_gateway_attaches_before_submit(service):
    async with await _vision_client(service, _MarkingVision()) as client:
        model_id = await _created(client)
        fb = await client.post("/api/v1/forward_backward", json=_image_fb_body(model_id, 1), headers=_headers())
        result = await _poll(client, fb.json()["request_id"])
    assert result.get("type") == "forward_backward", result
    (call,) = service.backend.named("forward_backward")
    ((_, datum),) = call["slot_datums"]
    assert datum["tokens"] == [1, 9, 9, 4, 6] and datum["vision"] == {"image_spans": [(1, 2)]}


async def test_a_proto_body_with_a_bad_image_keeps_the_queue_envelope(service):
    from tinker import types
    from tinker.proto.request_conv import forward_backward_request_to_proto

    chunks = [types.EncodedTextChunk(tokens=[1]), types.ImageChunk(data=b"PNG", format="png", expected_tokens=2)]
    datum = types.Datum(model_input=types.ModelInput(chunks=chunks), loss_fn_inputs={"target_tokens": [5, 5, 6]})
    async with await _vision_client(service, _MarkingVision("datum 0: image 0 does not decode")) as client:
        model_id = await _created(client)
        request = types.ForwardBackwardRequest(
            model_id=model_id,
            seq_id=1,
            forward_backward_input=types.ForwardBackwardInput(data=[datum], loss_fn="cross_entropy"),
        )
        body = forward_backward_request_to_proto(request).SerializeToString()
        headers = _headers() | {"content-type": "application/x-protobuf"}
        fb = await client.post("/api/v1/forward_backward", content=body, headers=headers)
        assert fb.status_code == 200 and fb.json()["model_id"] == model_id
        result = await _poll(client, fb.json()["request_id"])
    assert result["category"] == "user" and "does not decode" in result["error"]
    assert service.backend.named("forward_backward") == []


class _BrokenVision:
    def attach(self, payload: dict) -> None:
        raise ValueError("zip() argument 2 is shorter than argument 1")


async def test_an_unexpected_attach_error_still_settles_in_seq_order(service):
    async with await _vision_client(service, _BrokenVision()) as client:
        model_id = await _created(client)
        fb = await client.post("/api/v1/forward_backward", json=_image_fb_body(model_id, 1), headers=_headers())
        assert fb.status_code == 200
        result = await _poll(client, fb.json()["request_id"])
    assert result["category"] == "user" and "shorter" in result["error"]


class _PromptVision(_MarkingVision):
    """A vision gateway's sample side: pad id 9, images as URIs and digests."""

    image_pad_id = 9

    def prompt(self, tokens, images):
        filled = list(tokens)
        for image in images:
            filled[image["offset"] : image["offset"] + image["length"]] = [9] * image["length"]
        return filled, [f"uri:{image['data'].decode()}" for image in images], ["sha"] * len(images)


def _sample_body(chunks) -> dict:
    return {"model_path": "tinker://m/sampler_weights/s", "num_samples": 1, "prompt": {"chunks": chunks},
            "sampling_params": {"max_tokens": 4}}


async def _asample(service, vision, chunks, monkeypatch):
    seen = []
    monkeypatch.setattr(service, "submit_sample", lambda tenant, payload: (seen.append(payload), ("r", ["s"]))[1])
    async with await _vision_client(service, vision) as client:
        response = await client.post("/api/v1/asample", json=_sample_body(chunks), headers=_headers())
    return response, seen


async def test_a_vision_gateway_samples_an_image_prompt_with_pads_uris_and_digests(service, monkeypatch):
    image = {"type": "image", "data": base64.b64encode(b"PNG").decode(), "format": "png", "expected_tokens": 2}
    chunks = [{"type": "encoded_text", "tokens": [1]}, image, {"type": "encoded_text", "tokens": [4]}]
    response, (payload,) = await _asample(service, _PromptVision(), chunks, monkeypatch)
    assert response.status_code == 200
    assert payload["prompt_tokens"] == [1, 9, 9, 4]
    assert payload["images"] == ["uri:PNG"] and payload["image_sha256"] == ["sha"]


async def test_a_text_prompt_carrying_the_image_pad_is_refused_on_a_vision_gateway(service, monkeypatch):
    response, seen = await _asample(service, _PromptVision(), [{"type": "encoded_text", "tokens": [1, 9]}],
                                    monkeypatch)
    assert response.status_code == 400 and seen == []
    response, (payload,) = await _asample(service, None, [{"type": "encoded_text", "tokens": [1, 9]}], monkeypatch)
    assert payload["prompt_tokens"] == [1, 9] and "images" not in payload


async def test_a_text_only_gateway_refuses_an_image_prompt(service, monkeypatch):
    image = {"type": "image", "data": base64.b64encode(b"PNG").decode(), "format": "png", "expected_tokens": 2}
    response, seen = await _asample(service, None, [image], monkeypatch)
    assert response.status_code == 400 and "trains no images" in response.text and seen == []
