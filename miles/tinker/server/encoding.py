"""Translate SDK JSON requests and results.

Datums encode input x and explicit target labels t as x + [t[-1]],
so each output scores logprob(t[i] | x[0..i])."""

import base64
import binascii
import math
from typing import Literal

import pydantic

import tinker
from miles.tinker.core.input_validation import validate_save_options, validate_ttl_seconds
from miles.tinker.core.types import INTEGER_LOSS_INPUTS, LOSS_INPUT_KEYS, UserInputError
from tinker import types as tinker_types
from tinker.types.topk_logprobs import MASK_LOGPROB

# the SDK release whose request models and semantics this gateway is written and tested against
TINKER_SDK_VERSION = "0.42.0"
# client SDKs served: 0.36.0 differs from 0.42.0 only by its legacy load_weights addressing, kept below
CLIENT_SDK_VERSIONS = ("0.36.0", TINKER_SDK_VERSION)


class LegacyLoadWeightsRequest(pydantic.BaseModel):
    """0.36.0's load into an existing model (after create_model), gone from the 0.42.0 request model."""

    model_config = pydantic.ConfigDict(extra="forbid", protected_namespaces=())
    model_id: str
    seq_id: int | None = None
    path: str
    optimizer: bool
    optimizer_config: dict | None = None
    weights_access_token: str | None = None
    type: Literal["load_weights"] = "load_weights"

# JSON-wire request models; forward_backward travels as protobuf and its datums
# are checked in build_datum instead
REQUEST_TYPES = {
    "optim_step": tinker_types.OptimStepRequest,
    "save_state": tinker_types.SaveWeightsRequest,
    "load_state": tinker_types.LoadWeightsRequest,
    "save_weights_for_sampler": tinker_types.SaveWeightsForSamplerRequest,
    "save_weights_external": tinker_types.SaveWeightsExternalRequest,
}


def validate_against_sdk(request_type, payload: dict):
    """The pinned SDK's request models are the wire contract; reject what they reject."""
    try:
        return request_type.model_validate(payload)
    except pydantic.ValidationError as error:
        first = error.errors()[0]
        location = ".".join(str(part) for part in first["loc"])
        raise UserInputError(f"{location or 'request'}: {first['msg']}") from None


def assert_installed_sdk_version() -> None:
    if tinker.__version__ != TINKER_SDK_VERSION:
        raise RuntimeError(
            f"the gateway validates requests with tinker=={TINKER_SDK_VERSION}, found {tinker.__version__}; "
            f"pip install tinker=={TINKER_SDK_VERSION}"
        )


def validate_sdk_version(payload) -> None:
    """Other SDK versions send fields and semantics this gateway was not written for."""
    # compared before the strict model, which would reject a newer SDK's added fields with a less useful error
    client_version = payload.get("sdk_version") if isinstance(payload, dict) else None
    if client_version not in CLIENT_SDK_VERSIONS:
        raise UserInputError(
            f"Tinker SDK version mismatch: client is {client_version}, this gateway serves the "
            f"tinker=={TINKER_SDK_VERSION} wire schema; install that exact version"
        )
    validate_against_sdk(tinker_types.ClientConfigRequest, payload)


def validate_plain_adam(field: str, value, adam_type) -> None:
    if not isinstance(value, adam_type):
        raise UserInputError(
            f"{field} {value.model_dump()} is not supported: this gateway serves only plain Adam ({adam_type.__name__})"
        )


# the SDK's documented limit for age_encryption_recipients
MAX_AGE_RECIPIENTS = 10


def validate_age_recipients(recipients: list[str]) -> None:
    """Refuse a bad recipient before the export, not after the trainer wrote it."""
    if len(recipients) > MAX_AGE_RECIPIENTS:
        raise UserInputError(f"at most {MAX_AGE_RECIPIENTS} age recipients, got {len(recipients)}")
    if not recipients:
        return
    # imported here: only encrypted saves need it, and a gateway image installed with --no-deps may lack it
    import pyrage

    for recipient in recipients:
        try:
            # the trainer's export parses it the same way (adapter_exports.write_external_adapter)
            (pyrage.ssh if recipient.startswith("ssh-") else pyrage.x25519).Recipient.from_str(recipient)
        except pyrage.RecipientError as error:
            raise UserInputError(f"{recipient!r} is not an age recipient (age1... or ssh-...): {error}") from None


def validate_create_model(payload: dict) -> None:
    # The SDK has no full-training creation helper: ``parameterization`` is this gateway's extension, checked
    # against the trainer mode by the service; the remaining fields are the SDK's.
    request = validate_against_sdk(
        tinker_types.CreateModelRequest, {k: v for k, v in payload.items() if k != "parameterization"}
    )
    validate_plain_adam("optimizer_config", request.optimizer_config, tinker_types.AdamOptimizerConfig)


def validate_sample_options(request) -> None:
    """Reject sampling options the gateway does not serve instead of sampling without them."""
    unsupported = {
        "topk_sample_logprobs": request.topk_sample_logprobs,
        "target_prompt_logprobs": request.target_prompt_logprobs is not None,
        "prompt_alt_tokens_k": request.prompt_alt_tokens_k,
        "prompt_logprobs_last_n": request.prompt_logprobs_last_n is not None,
        "record_stability_info": request.record_stability_info,
    }
    for field, requested in unsupported.items():
        if requested and field == "record_stability_info":
            raise UserInputError(
                "record_stability_info is not supported by this gateway, so neither is loss_fn 'stable_reinforce'; "
                "train with importance_sampling, ppo, cispo or gspo"
            )
        if requested:
            raise UserInputError(f"{field} is not supported by this gateway")


def validate_create_sampling_session(payload: dict) -> None:
    validate_against_sdk(tinker_types.CreateSamplingSessionRequest, payload)


def decode_command(op: str, payload: dict) -> tuple[str, dict]:
    """Decode content errors into ordered failures when the envelope is identifiable."""
    assert op == "forward_backward" or op in REQUEST_TYPES, f"unhandled command op {op!r}"
    try:
        envelope = {"model_id": payload["model_id"], "seq_id": payload["seq_id"]}
    except KeyError as error:
        raise UserInputError(f"missing command envelope field {error.args[0]!r}") from None
    try:
        return _decode_command(op, payload, envelope)
    except (UserInputError, KeyError, TypeError, ValueError, IndexError) as error:
        if op == "forward_backward" and payload.get("forward_only"):
            op = "forward_only"
        return op, envelope | {"validation_error": str(error)}


def _legacy_load(payload: dict) -> dict:
    """0.36.0's load into a model made by create_model; 0.42.0 loads only through decode_create_via_load."""
    request = validate_against_sdk(LegacyLoadWeightsRequest, payload)
    if request.optimizer_config is not None:
        raise UserInputError("optimizer_config only configures a model created by load_weights, not an existing one")
    return {"path": request.path, "optimizer": request.optimizer, "weights_access_token": request.weights_access_token}


def decode_create_via_load(payload: dict) -> dict:
    """0.42.0 creates a training model by loading a checkpoint into it (the model's first request)."""
    request = validate_against_sdk(tinker_types.LoadWeightsRequest, payload)
    if request.optimizer_config is not None:
        validate_plain_adam("optimizer_config", request.optimizer_config, tinker_types.AdamOptimizerConfig)
    # user_metadata is descriptive (tinker_cookbook sends its recipe on resume): ignored, as on create_model
    return {
        "session_id": request.session_id,
        "model_seq_id": request.model_seq_id,
        "base_model": request.base_model,
        "path": request.path,
        "optimizer": request.optimizer,
        "weights_access_token": request.weights_access_token,
    }


def _decode_command(op: str, payload: dict, decoded: dict) -> tuple[str, dict]:
    if op == "forward_backward":
        fb_input = payload["forward_backward_input"]
        datums = [
            (*model_input_parts(datum["model_input"]), _decode_inputs(datum["loss_fn_inputs"]))
            for datum in fb_input["data"]
        ]
        decoded |= {
            "datums": [
                build_datum(tokens, inputs, i, images) for i, (tokens, images, inputs) in enumerate(datums)
            ],
            "loss_fn": fb_input["loss_fn"],
            "loss_fn_config": fb_input.get("loss_fn_config") or {},
        }
        return ("forward_only" if payload.get("forward_only") else op), decoded
    if op == "load_state":
        # the 0.42.0 request model has no envelope: what reaches here is 0.36.0's load
        return op, decoded | _legacy_load(payload)
    request = validate_against_sdk(REQUEST_TYPES[op], payload)
    if op == "optim_step":
        validate_plain_adam("optim_params", request.optim_params, tinker_types.AdamParams)
        # model_dump fills every default so core and the executor can require every key
        return op, decoded | {"adam_params": request.optim_params.model_dump()}
    if op == "save_state":
        validate_save_options(request.ttl_seconds, request.user_metadata)
        return op, decoded | {"name": request.path, "overwrite": request.overwrite, "ttl_seconds": request.ttl_seconds}
    if op == "save_weights_for_sampler":
        validate_save_options(request.ttl_seconds, request.user_metadata)
        return op, decoded | {"sampler_path": request.path, "ttl_seconds": request.ttl_seconds}
    if op == "save_weights_external":
        validate_ttl_seconds(request.ttl_seconds)
        recipients = request.age_encryption_recipients or []
        validate_age_recipients(recipients)
        return op, decoded | {
            "name": request.path,
            "ttl_seconds": request.ttl_seconds,
            "age_encryption_recipients": recipients,
        }
    raise AssertionError(f"unhandled command op {op!r}")


def model_input_tokens(model_input: dict) -> list[int]:
    """Text-only model input (sampling): any other chunk is refused."""
    tokens: list[int] = []
    for chunk in model_input["chunks"]:
        if chunk.get("type") != "encoded_text":
            raise UserInputError(f"unsupported model_input chunk type: {chunk.get('type')}")
        tokens.extend(chunk["tokens"])
    return tokens


# token slot an image fills until the vision preprocessor writes the image pad id there
IMAGE_PLACEHOLDER = -1
IMAGE_FORMATS = ("png", "jpeg")


def model_input_parts(model_input: dict) -> tuple[list[int], list[dict]]:
    """Text and image chunks -> tokens with IMAGE_PLACEHOLDER runs, and the images in order."""
    tokens: list[int] = []
    images: list[dict] = []
    for chunk in model_input["chunks"]:
        kind = chunk.get("type")
        if kind == "encoded_text":
            tokens.extend(chunk["tokens"])
        elif kind == "image":
            try:
                data = base64.b64decode(chunk.get("data") or "", validate=True)
            except (binascii.Error, TypeError):
                raise UserInputError(f"image {len(images)}: data is not base64") from None
            append_image(tokens, images, data, chunk.get("format"), chunk.get("expected_tokens"))
        else:
            raise UserInputError(f"unsupported model_input chunk type: {kind}")
    return tokens, images


def append_image(tokens: list[int], images: list[dict], data: bytes, fmt, expected_tokens) -> None:
    """One image chunk: a placeholder run of expected_tokens slots and its part."""
    index = len(images)
    if fmt not in IMAGE_FORMATS:
        raise UserInputError(f"image {index}: format {fmt!r} is not one of {IMAGE_FORMATS}")
    if isinstance(expected_tokens, bool) or not isinstance(expected_tokens, int) or expected_tokens <= 0:
        raise UserInputError(
            f"image {index}: expected_tokens must be the image's token count (> 0), got {expected_tokens!r}"
        )
    images.append({"offset": len(tokens), "length": expected_tokens, "data": data, "format": fmt})
    tokens.extend([IMAGE_PLACEHOLDER] * expected_tokens)


def build_datum(
    input_tokens: list[int], inputs: dict[str, list], index: int, images: list[dict] | None = None
) -> dict:
    """One decoded datum (token list + loss_fn_inputs lists) -> internal datum."""
    unknown = set(inputs) - set(LOSS_INPUT_KEYS) - {"target_tokens"}
    if unknown:
        raise UserInputError(f"datum {index}: unknown loss_fn_inputs {sorted(unknown)}")
    for name, values in inputs.items():
        if any(isinstance(value, (list, tuple)) for value in values):
            raise UserInputError(
                f"datum {index}: loss_fn_inputs[{name!r}] must be 1-D; multi-target inputs are not supported"
            )
    targets = list(inputs["target_tokens"])
    if len(targets) != len(input_tokens):
        raise UserInputError(
            f"datum {index}: target_tokens length {len(targets)} != model_input length {len(input_tokens)}"
        )
    datum = {"tokens": input_tokens + targets[-1:], "target_len": len(targets), "target_tokens": targets}
    if images:
        datum["images"] = images
    for wire_key, datum_key in LOSS_INPUT_KEYS.items():
        if wire_key in inputs:
            # integer inputs are kept as sent: validation refuses a float key (its low bits are already lost)
            values = inputs[wire_key]
            datum[datum_key] = list(values) if wire_key in INTEGER_LOSS_INPUTS else [float(v) for v in values]
    return datum


def _decode_inputs(loss_fn_inputs: dict) -> dict[str, list]:
    return {name: tensor_data_to_list(value) for name, value in loss_fn_inputs.items()}


def tensor_data_to_list(tensor_data) -> list:
    if isinstance(tensor_data, list):
        return tensor_data
    if not isinstance(tensor_data, dict):
        raise UserInputError(f"expected TensorData, got {type(tensor_data).__name__}")
    if len(tensor_data.get("shape") or []) > 1:
        raise UserInputError("multi-target inputs are not supported; loss_fn_inputs must be 1-D")
    if tensor_data.get("sparse_crow_indices") is not None:
        return _dense_from_csr(tensor_data)
    data = tensor_data.get("data")
    if data is None:
        raise UserInputError("TensorData without data")
    return list(data)


def _dense_from_csr(tensor_data: dict) -> list:
    (length,) = tensor_data["shape"]
    if len(tensor_data["sparse_crow_indices"]) != 2:
        raise UserInputError("1-D CSR expected")
    dense = [0] * length
    for col, value in zip(tensor_data["sparse_col_indices"], tensor_data["data"], strict=True):
        dense[col] = value
    return dense


def decode_sample_request(payload: dict) -> dict:
    """Image chunks leave IMAGE_PLACEHOLDER runs and ``images`` parts; the app's vision preprocessor fills them."""
    request = validate_against_sdk(tinker_types.SampleRequest, payload)
    validate_sample_options(request)
    tokens, images = model_input_parts(payload["prompt"])
    decoded = {
        "model_path": request.model_path,
        "base_model": request.base_model,
        "sampling_session_id": request.sampling_session_id,
        "seq_id": request.seq_id,
        "num_samples": request.num_samples,
        "prompt_tokens": tokens,
        "sampling_params": request.sampling_params.model_dump(),
        "prompt_logprobs": bool(request.prompt_logprobs),
        "topk_prompt_logprobs": request.topk_prompt_logprobs,
    }
    if images:
        decoded["images"] = images
    return decoded


# -------- result rendering (JSON; proto_codec renders the binary forms) --------


def render_result(result: dict) -> dict:
    op = result["op"]
    if op in ("forward_backward", "forward_only"):
        outputs = result["outputs"]
        return {
            "type": "forward_backward",
            "loss_fn_output_type": "ArrayRecord",
            "loss_fn_outputs": [
                {
                    "loss:sum": _tensor_json([output["loss"]]),
                    "logprobs": _tensor_json(output["logprobs"]),
                    **{key: _tensor_json(output[key], dtype) for key, dtype in EXTRA_OUTPUTS.items() if key in output},
                }
                for output in outputs
            ],
            "metrics": {"loss:sum": float(sum(output["loss"] for output in outputs))},
        }
    if op == "sample":
        rendered = {"type": "sample", "sequences": result["sequences"]}
        if result.get("prompt_logprobs") is not None:
            rendered["prompt_logprobs"] = [
                None if math.isnan(logprob) else logprob for logprob in result["prompt_logprobs"]
            ]
        if result.get("topk_prompt_logprobs") is not None:
            topk = result["topk_prompt_logprobs"]
            rendered["topk_prompt_logprobs"] = [
                [
                    (token_id, logprob)
                    for token_id, logprob in zip(ids, probs, strict=True)
                    if (token_id, logprob) != (0, MASK_LOGPROB)
                ]
                or None
                for ids, probs in zip(topk["token_ids"], topk["logprobs"], strict=True)
            ]
        return rendered
    if op == "create_model":
        return {"type": "create_model", "model_id": result["model_id"]}
    if op == "save_state":
        return {"type": "save_weights", "path": result["path"]}
    if op == "save_weights_for_sampler":
        rendered = {"type": "save_weights_for_sampler", "path": result["path"]}
        if "sampling_session_id" in result:
            rendered["sampling_session_id"] = result["sampling_session_id"]
        return rendered
    if op == "save_weights_external":
        return {"type": "save_weights_external", "path": result["path"], "size_bytes": result["size_bytes"]}
    if op == "load_state":
        # a create-via-load names the model it made (the SDK derives the same id)
        return {"type": "load_weights"} | {key: result[key] for key in ("model_id", "path") if key in result}
    if op == "optim_step":
        return {"type": "optim_step", "metrics": result["metrics"]}
    raise AssertionError(f"unrenderable result op {op!r}")


# optional per-datum loss outputs (gumbel_match) and their wire dtype
EXTRA_OUTPUTS = {"vstar": "int64", "match": "float32", "gap": "float32", "stochastic": "float32", "gate": "float32",
                 "drawn": "float32"}


def _tensor_json(values: list[float], dtype: str = "float32") -> dict:
    return {"dtype": dtype, "shape": [len(values)], "data": values}
