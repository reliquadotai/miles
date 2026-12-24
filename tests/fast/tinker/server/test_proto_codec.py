"""Protobuf and JSON preserve the same datums and SDK result shapes."""

import pytest

tinker = pytest.importorskip("tinker")

from miles.tinker.server.encoding import decode_command  # noqa: E402
from miles.tinker.server.proto_codec import (  # noqa: E402
    decode_forward_backward_request,
    encode_forward_backward_output,
    encode_sample_response,
    maybe_decompress,
)
from tinker import types  # noqa: E402
from tinker.proto.request_conv import forward_backward_request_to_proto  # noqa: E402
from tinker.proto.response_conv import deserialize_forward_backward_output, deserialize_sample_response  # noqa: E402

TOKENS = [3, 1, 4, 1, 5]


def _sdk_request(loss_fn_inputs: dict) -> bytes:
    datum = types.Datum(
        model_input=types.ModelInput.from_ints(TOKENS[:-1]),
        loss_fn_inputs={"target_tokens": TOKENS[1:], **loss_fn_inputs},
    )
    request = types.ForwardBackwardRequest(
        model_id="model-x",
        seq_id=7,
        forward_backward_input=types.ForwardBackwardInput(
            data=[datum], loss_fn="cross_entropy", loss_fn_config={"beta": 0.5}
        ),
    )
    return forward_backward_request_to_proto(request).SerializeToString()


def test_an_sdk_proto_request_decodes_to_internal_datums():
    op, decoded = decode_forward_backward_request(_sdk_request({"weights": [1.0, 0.0, 1.0, 1.0]}))

    assert (op, decoded["model_id"], decoded["seq_id"]) == ("forward_backward", "model-x", 7)
    assert decoded["loss_fn_config"] == {"beta": 0.5}
    assert decoded["datums"] == [
        {"tokens": TOKENS, "target_len": 4, "target_tokens": TOKENS[1:], "weights": [1.0, 0.0, 1.0, 1.0]}
    ]


def test_both_wire_halves_produce_the_same_datums():
    proto_datums = decode_forward_backward_request(_sdk_request({"weights": [1.0, 1.0, 1.0, 1.0]}))[1]["datums"]
    _, json_decoded = decode_command(
        "forward_backward",
        {
            "model_id": "model-x",
            "seq_id": 7,
            "forward_backward_input": {
                "data": [
                    {
                        "model_input": {"chunks": [{"type": "encoded_text", "tokens": TOKENS[:-1]}]},
                        "loss_fn_inputs": {"target_tokens": TOKENS[1:], "weights": [1.0, 1.0, 1.0, 1.0]},
                    }
                ],
                "loss_fn": "cross_entropy",
            },
        },
    )
    assert proto_datums == json_decoded["datums"]


def test_a_sparse_tensor_decodes_dense():
    sparse = types.TensorData(
        dtype="float32", shape=[4], data=[2.0], sparse_crow_indices=[0, 1], sparse_col_indices=[2]
    )
    _, decoded = decode_forward_backward_request(_sdk_request({"weights": sparse}))
    assert decoded["datums"][0]["weights"] == [0.0, 0.0, 2.0, 0.0]


def test_a_zstd_body_decompresses():
    zstandard = pytest.importorskip("zstandard")
    body = _sdk_request({"weights": [1.0, 1.0, 1.0, 1.0]})
    compressed = zstandard.ZstdCompressor().compress(body)

    assert maybe_decompress(compressed, "zstd") == body
    assert maybe_decompress(body, None) == body


def test_the_sdk_parses_our_forward_backward_output():
    encoded = encode_forward_backward_output(
        {
            "op": "forward_backward",
            "outputs": [{"loss": 2.5, "logprobs": [-0.1, -0.2]}, {"loss": 1.0, "logprobs": [-0.3]}],
        }
    )
    parsed = deserialize_forward_backward_output(encoded)

    assert parsed.metrics["loss:sum"] == pytest.approx(3.5)
    assert [list(record["loss:sum"].data) for record in parsed.loss_fn_outputs] == [[2.5], [1.0]]
    assert list(parsed.loss_fn_outputs[0]["logprobs"].data) == pytest.approx([-0.1, -0.2])


def test_the_sdk_parses_our_sample_response():
    encoded = encode_sample_response(
        {
            "op": "sample",
            "sequences": [{"sequence_id": "s", "tokens": [5, 6], "logprobs": [-0.5, -0.6], "stop_reason": "length"}],
            "prompt_logprobs": [-1.0, -2.0],
            "topk_prompt_logprobs": {"token_ids": [[1, 2]], "logprobs": [[-0.1, -0.2]]},
        }
    )
    parsed = deserialize_sample_response(encoded)

    sequence = parsed.sequences[0]
    assert (list(sequence.tokens), sequence.stop_reason) == ([5, 6], "length")
    assert list(sequence.logprobs) == pytest.approx([-0.5, -0.6])
    assert list(parsed.prompt_logprobs) == pytest.approx([-1.0, -2.0])
    assert parsed.topk_prompt_logprobs == [[(1, pytest.approx(-0.1)), (2, pytest.approx(-0.2))]]


@pytest.mark.parametrize("forward_only", [False, True])
@pytest.mark.parametrize("invalid", ["missing_targets", "bad_shape"])
def test_content_errors_preserve_the_model_queue_envelope(forward_only, invalid):
    from tinker.proto import tinker_public_pb2 as public_pb

    request = public_pb.ForwardBackwardRequest()
    request.ParseFromString(_sdk_request({"weights": [1.0] * 4}))
    request.forward_only = forward_only
    if invalid == "missing_targets":
        del request.data[0].loss_fn_inputs["target_tokens"]
    else:
        request.data[0].loss_fn_inputs["weights"].shape.append(2)
    op, decoded = decode_forward_backward_request(request.SerializeToString())
    assert op == ("forward_only" if forward_only else "forward_backward")
    assert decoded["model_id"] == "model-x" and decoded["seq_id"] == 7
    assert decoded["validation_error"]


def _image_request(image: "types.ImageChunk") -> tuple[bytes, dict]:
    chunks = [types.EncodedTextChunk(tokens=[1, 2]), image, types.EncodedTextChunk(tokens=[4])]
    datum = types.Datum(model_input=types.ModelInput(chunks=chunks), loss_fn_inputs={"target_tokens": 6 * [7]})
    request = types.ForwardBackwardRequest(
        model_id="model-x",
        seq_id=7,
        forward_backward_input=types.ForwardBackwardInput(data=[datum], loss_fn="cross_entropy"),
    )
    json_chunks = [
        {"type": "encoded_text", "tokens": [1, 2]},
        image.model_dump(mode="json"),
        {"type": "encoded_text", "tokens": [4]},
    ]
    json_datum = {"model_input": {"chunks": json_chunks}, "loss_fn_inputs": {"target_tokens": 6 * [7]}}
    json_body = {
        "model_id": "model-x",
        "seq_id": 7,
        "forward_backward_input": {"data": [json_datum], "loss_fn": "cross_entropy"},
    }
    return forward_backward_request_to_proto(request).SerializeToString(), json_body


def test_an_sdk_proto_image_chunk_decodes_like_json():
    proto_body, json_body = _image_request(types.ImageChunk(data=b"PNG", format="png", expected_tokens=3))
    _, proto_decoded = decode_forward_backward_request(proto_body)
    _, json_decoded = decode_command("forward_backward", json_body)
    assert proto_decoded["datums"] == json_decoded["datums"]
    assert proto_decoded["datums"][0]["images"] == [{"offset": 2, "length": 3, "data": b"PNG", "format": "png"}]


def test_a_proto_image_without_expected_tokens_keeps_the_envelope():
    body, _ = _image_request(types.ImageChunk(data=b"PNG", format="png"))
    _, decoded = decode_forward_backward_request(body)
    assert (decoded["model_id"], decoded["seq_id"]) == ("model-x", 7)
    assert "expected_tokens" in decoded["validation_error"]


def test_a_proto_image_with_override_dimensions_is_refused():
    from tinker.proto import tinker_public_pb2 as public_pb

    request = public_pb.ForwardBackwardRequest()
    request.ParseFromString(_image_request(types.ImageChunk(data=b"PNG", format="png", expected_tokens=3))[0])
    request.data[0].model_input[1].image.override_dimensions.width = 8
    _, decoded = decode_forward_backward_request(request.SerializeToString())
    assert "override_dimensions" in decoded["validation_error"]
