"""Tinker SDK endpoints with JSON/protobuf translation and tenant authentication."""

import asyncio
import hashlib
import hmac
import ipaddress
import json
import os
from contextlib import suppress

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from miles.tinker.core.future import FAILED, PENDING
from miles.tinker.core.service import FinalSaveError, TinkerService
from miles.tinker.core.types import MirrorError, NotFoundError, OwnershipError, UserInputError
from miles.tinker.server.encoding import (
    decode_command,
    decode_create_via_load,
    decode_sample_request,
    render_result,
    validate_create_model,
    validate_create_sampling_session,
    validate_sdk_version,
)
from miles.tinker.server.proto_codec import (
    PROTO_CONTENT_TYPE,
    PROTO_ENCODERS,
    decode_forward_backward_request,
    maybe_decompress,
)
from miles.tinker.server.vision import VisionPreprocessor

RETRIEVE_LONG_POLL_S = 30.0

COMMAND_ROUTES = {
    "/api/v1/optim_step": "optim_step",
    "/api/v1/save_weights": "save_state",
    "/api/v1/save_weights_for_sampler": "save_weights_for_sampler",
    "/api/v1/save_weights_external": "save_weights_external",
}
_DOWNLOAD_CHUNK_BYTES = 1 << 20


def _open_with_size(path: str):
    handle = open(path, "rb")
    return handle, os.fstat(handle.fileno()).st_size


API_KEY_SHA256S_ENV = "RELIQUARY_TINKER_API_KEY_SHA256S"


def allowed_key_digests(env=os.environ) -> frozenset[str] | None:
    """The sha256 of each API key this gateway serves (``RELIQUARY_TINKER_API_KEY_SHA256S``, comma-separated: a
    Reliquary Tinker order's pod, public, serves its customer's keys only); None when unset (any key, the lab)."""
    raw = str(env.get(API_KEY_SHA256S_ENV, "")).strip()
    if not raw:
        return None
    return frozenset(d.strip().lower() for d in raw.split(",") if d.strip())


def _tenant(request: Request) -> str:
    """Require X-API-Key or a bearer token to establish the tenant identity (and, with an allow list, one of its
    keys)."""
    key = (
        request.headers.get("x-api-key")
        or (request.headers.get("authorization") or "").removeprefix("Bearer ").strip()
    )
    if not key:
        raise UserInputError("missing API key: send it in the X-API-Key header")
    allowed = request.app.state.allowed_key_digests
    if allowed is not None and hashlib.sha256(key.encode()).hexdigest() not in allowed:
        raise OwnershipError("unknown API key")
    return key


# a proxy (the order's tunnel connects from loopback) names the real client in one of these
_FORWARDING_HEADERS = ("cf-connecting-ip", "cf-ray", "x-forwarded-for", "x-real-ip", "forwarded")


INTERNAL_TOKEN_ENV = "RELIQUARY_TINKER_INTERNAL_TOKEN"


def internal_token(env=os.environ) -> str | None:
    """The pod wrapper's token for ``/internal/*`` (``RELIQUARY_TINKER_INTERNAL_TOKEN``); None disables those routes."""
    return str(env.get(INTERNAL_TOKEN_ENV, "")).strip() or None


def _from_the_wrapper(request: Request, token: str | None) -> bool:
    if token is None:
        return False
    sent = (request.headers.get("authorization") or "").removeprefix("Bearer ").strip()
    return hmac.compare_digest(sent.encode(), token.encode()) and _from_this_host(request)


def _from_this_host(request: Request) -> bool:
    if request.client is None or any(header in request.headers for header in _FORWARDING_HEADERS):
        return False
    try:
        return ipaddress.ip_address(request.client.host).is_loopback
    except ValueError:
        return False


NO_VISION = "this gateway trains no images (start it with --tinker-vision)"


async def _attach_images(payload: dict, vision: VisionPreprocessor | None) -> dict:
    """Image datums get their vision inputs; a refusal keeps the queue envelope, like any content error."""
    if "validation_error" in payload or not any("images" in datum for datum in payload["datums"]):
        return payload
    envelope = {"model_id": payload["model_id"], "seq_id": payload["seq_id"]}
    if vision is None:
        return envelope | {"validation_error": NO_VISION}
    try:
        # the image processor is CPU-bound
        await asyncio.to_thread(vision.attach, payload)
    except (UserInputError, KeyError, TypeError, ValueError, IndexError) as error:
        # as decode_command: a refused datum must not leave a hole in the model's seq order
        return envelope | {"validation_error": str(error)}
    return payload


async def _sample_images(payload: dict, vision: VisionPreprocessor | None) -> dict:
    """An image prompt: pad ids in its runs, its images as data URIs for the miners and their sha256 for the
    sample registry. A text prompt on a vision gateway may not carry the pad id (it would pass for an image)."""
    images = payload.pop("images", None)
    if not images:
        if vision is not None and vision.image_pad_id in payload["prompt_tokens"]:
            raise UserInputError("the image pad token appears outside an image chunk")
        return payload
    if vision is None:
        raise UserInputError(NO_VISION)
    tokens, uris, digests = await asyncio.to_thread(vision.prompt, payload["prompt_tokens"], images)
    return payload | {"prompt_tokens": tokens, "images": uris, "image_sha256": digests}


def build_app(
    service: TinkerService,
    *,
    allowed_keys: frozenset[str] | None = None,
    internal_token: str | None = None,
    vision: VisionPreprocessor | None = None,
) -> FastAPI:
    """``internal_token`` None: no wrapper token, the internal routes answer 403.
    ``vision`` None: image datums are refused."""
    app = FastAPI()
    app.state.allowed_key_digests = allowed_key_digests() if allowed_keys is None else allowed_keys
    app.state.internal_token = internal_token

    @app.exception_handler(UserInputError)
    async def _user_error(request: Request, error: UserInputError):
        return JSONResponse(status_code=400, content={"error": str(error)})

    @app.exception_handler(OwnershipError)
    async def _ownership_error(request: Request, error: OwnershipError):
        return JSONResponse(status_code=403, content={"error": str(error)})

    @app.exception_handler(NotFoundError)
    async def _not_found(request: Request, error: NotFoundError):
        return JSONResponse(status_code=404, content={"error": str(error)})

    @app.exception_handler(MirrorError)
    async def _mirror_error(request: Request, error: MirrorError):
        # the market's refusal keeps its status; no answer (transport, 5xx) is a retryable 503
        status = {"scope": 403, "size": 413}.get(error.code, 409 if error.code else 503)
        return JSONResponse(status_code=status, content={"error": str(error)})

    @app.post("/internal/final_save")
    async def final_save(request: Request):
        """The pod wrapper, once the order stopped: save every live model, then refuse training."""
        if not _from_the_wrapper(request, app.state.internal_token):
            return JSONResponse(status_code=403, content={"error": "the pod wrapper's token, from this host only"})
        try:
            return {"model_ids": await service.final_save()}
        except FinalSaveError as error:
            # the wrapper retries; models already saved are skipped then
            return JSONResponse(status_code=503, content={"error": str(error)})

    @app.get("/api/v1/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.post("/api/v1/client/config")
    async def client_config(request: Request):
        try:
            payload = await request.json()
        except json.JSONDecodeError:
            raise UserInputError("client/config needs a JSON body carrying sdk_version") from None
        validate_sdk_version(payload)
        return {}

    @app.post("/api/v1/client/dynamic_config")
    @app.get("/api/v1/client/dynamic_config")
    async def client_dynamic_config():
        return {}

    @app.post("/api/v1/telemetry")
    async def telemetry():
        return {"status": "accepted"}

    @app.post("/api/v1/create_session")
    async def create_session(request: Request):
        session_id = service.create_session(_tenant(request))
        return {"type": "create_session", "session_id": session_id}

    @app.post("/api/v1/session_heartbeat")
    async def session_heartbeat(request: Request):
        tenant = _tenant(request)
        payload = await request.json()
        if not service.heartbeat(tenant, payload["session_id"]):
            return JSONResponse(status_code=410, content={"error": "unknown or expired session"})
        return {"type": "session_heartbeat"}

    @app.post("/api/v1/sessions/{session_id}/finish")
    async def finish_session(session_id: str, request: Request):
        payload = await request.json()
        reason = payload["reason"]["type"]
        if reason not in ("success", "errored", "interrupted"):
            raise UserInputError(f"unknown session finish reason {reason!r}")
        if not await service.finish_session(_tenant(request), session_id, reason, payload["detail"]):
            return JSONResponse(status_code=410, content={"error": "session lease expired before it finished"})
        return Response(status_code=204)

    @app.post("/api/v1/get_server_capabilities")
    @app.get("/api/v1/get_server_capabilities")
    async def get_server_capabilities():
        return {"supported_models": [{"model_name": service.config.base_model, "trainable": True, "sampleable": True}]}

    @app.post("/api/v1/create_model")
    async def create_model(request: Request):
        payload = await request.json()
        validate_create_model(payload)
        request_id, model_id = service.create_model(_tenant(request), payload)
        return {"request_id": request_id, "model_id": model_id}

    @app.post("/api/v1/get_info")
    async def get_info(request: Request):
        payload = await request.json()
        record = service.get_model(_tenant(request), payload["model_id"])
        return {
            "type": "get_info",
            "model_id": record.model_id,
            "model_name": record.base_model,
            "is_lora": not service.config.full_training,
            "lora_rank": record.lora_rank,
            "model_data": {"model_name": record.base_model},
        }

    @app.post("/api/v1/forward_backward")
    async def forward_backward(request: Request):
        if PROTO_CONTENT_TYPE in request.headers.get("content-type", ""):
            body = maybe_decompress(await request.body(), request.headers.get("content-encoding"))
            op, payload = decode_forward_backward_request(body)
        else:
            op, payload = decode_command("forward_backward", await request.json())
        payload = await _attach_images(payload, vision)
        request_id = service.submit(_tenant(request), op, payload)
        return {"request_id": request_id, "model_id": payload["model_id"]}

    for route, route_op in COMMAND_ROUTES.items():

        def _command_handler(route_op: str):
            async def command(request: Request):
                op, payload = decode_command(route_op, await request.json())
                request_id = service.submit(_tenant(request), op, payload)
                return {"request_id": request_id, "model_id": payload["model_id"]}

            return command

        app.post(route)(_command_handler(route_op))

    @app.post("/api/v1/load_weights")
    async def load_weights(request: Request):
        payload = await request.json()
        tenant = _tenant(request)
        if isinstance(payload, dict) and "model_id" in payload:
            # SDK 0.36.0: a load into a model create_model made
            op, decoded = decode_command("load_state", payload)
            await service.ensure_local_checkpoint(decoded["weights_access_token"] or tenant, decoded["path"])
            request_id = service.submit(tenant, op, decoded)
            return {"request_id": request_id, "model_id": decoded["model_id"]}
        # a state saved by a lost pod is fetched from the market's bucket first
        decoded = decode_create_via_load(payload)
        await service.ensure_local_checkpoint(decoded["weights_access_token"] or tenant, decoded["path"])
        request_id, model_id = service.create_model_via_load(tenant, decoded)
        return {"request_id": request_id, "model_id": model_id}

    @app.post("/api/v1/weights_info")
    async def weights_info(request: Request):
        payload = await request.json()
        tenant = _tenant(request)
        await service.ensure_local_checkpoint(tenant, payload["tinker_path"])
        return service.weights_info(tenant, payload["tinker_path"])

    # checkpoint_id is "<kind>/<name>"
    @app.get("/api/v1/training_runs/{model_id}/checkpoints/{checkpoint_id:path}/external_weights_urls")
    async def external_weights_urls(model_id: str, checkpoint_id: str, request: Request):
        public_url = service.config.public_url
        base_url = public_url.rstrip("/") + "/" if public_url is not None else str(request.base_url)
        return await service.external_weights_urls(_tenant(request), model_id, checkpoint_id, base_url)

    @app.put("/api/v1/training_runs/{model_id}/checkpoints/{checkpoint_id:path}/ttl")
    async def set_checkpoint_ttl(model_id: str, checkpoint_id: str, request: Request):
        payload = await request.json()
        await service.set_checkpoint_ttl(_tenant(request), model_id, checkpoint_id, payload["ttl_seconds"])
        return None

    @app.delete("/api/v1/training_runs/{model_id}/checkpoints/{checkpoint_id:path}")
    async def delete_checkpoint(model_id: str, checkpoint_id: str, request: Request):
        await service.delete_checkpoint(_tenant(request), model_id, checkpoint_id)
        return None

    @app.get("/api/v1/external_weights/{token}/{filename:path}")
    async def download_external_weights(token: str, filename: str):
        """The URL is the credential (the SDK downloads without one). The file is opened before the headers go
        out, so a concurrent delete yields the complete file or a 404, never a truncated one."""
        path = await service.download_path(token, filename)
        try:
            # shared storage: keep the event loop serving
            handle, size = await asyncio.to_thread(_open_with_size, path)
        except FileNotFoundError:
            raise NotFoundError(f"{filename} was deleted") from None

        def chunks():
            with handle:
                while chunk := handle.read(_DOWNLOAD_CHUNK_BYTES):
                    yield chunk

        return StreamingResponse(
            chunks(), media_type="application/octet-stream", headers={"Content-Length": str(size)}
        )

    @app.post("/api/v1/retrieve_future")
    async def retrieve_future(request: Request):
        payload = await request.json()
        future = service.retrieve_future(_tenant(request), payload["request_id"])
        if future is None:
            return JSONResponse(status_code=410, content={"error": "unknown or expired request"})
        if future.state == PENDING:
            # long-poll: the SDK retries try_again with no backoff, so answer on
            # settlement instead of turning every pending future into a busy-poll
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(future.settled.wait(), timeout=RETRIEVE_LONG_POLL_S)
        if future.state == PENDING:
            return {"type": "try_again", "queue_state": "active"}
        if future.state == FAILED:
            return {"error": future.error, "category": future.error_category}
        encoder = PROTO_ENCODERS.get(future.result["op"])
        if encoder is not None and PROTO_CONTENT_TYPE in request.headers.get("accept", ""):
            return Response(content=encoder(future.result), media_type=PROTO_CONTENT_TYPE)
        return render_result(future.result)

    @app.post("/api/v1/cancel_future")
    async def cancel_future(request: Request):
        payload = await request.json()
        service.cancel(_tenant(request), payload["request_id"])
        return {"status": "ok"}

    @app.post("/api/v1/create_sampling_session")
    async def create_sampling_session(request: Request):
        payload = await request.json()
        validate_create_sampling_session(payload)
        sampling_session_id = service.create_sampling_session(_tenant(request), payload)
        return {"type": "create_sampling_session", "sampling_session_id": sampling_session_id}

    @app.get("/api/v1/samplers/{sampling_session_id}")
    async def get_sampler(sampling_session_id: str, request: Request):
        return service.get_sampler(_tenant(request), sampling_session_id)

    @app.post("/api/v1/asample")
    async def asample(request: Request):
        payload = await _sample_images(decode_sample_request(await request.json()), vision)
        request_id, sequence_ids = service.submit_sample(_tenant(request), payload)
        return {"request_id": request_id, "sample_sequence_ids": sequence_ids}

    return app
