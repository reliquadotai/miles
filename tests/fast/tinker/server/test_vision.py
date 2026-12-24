"""The gateway's image preprocessing: pad ids, vision inputs and the expected_tokens check."""

import io
import os

import numpy as np
import pytest
from PIL import Image

from miles.tinker.core.types import UserInputError
from miles.tinker.server.encoding import IMAGE_PLACEHOLDER as P
from miles.tinker.server.vision import VisionPreprocessor


def png(height: int, width: int, color=(200, 10, 10)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    return buffer.getvalue()


class FakeProcessor:
    """An image of h x w px gives grid [1, 2h, 2w]: h*w tokens at merge size 2."""

    def __init__(self):
        self.calls = []

    def __call__(self, *, images, return_tensors):
        self.calls.append([image.mode for image in images])
        grids = [[1, 2 * image.height, 2 * image.width] for image in images]
        rows = sum(t * h * w for t, h, w in grids)
        return {"pixel_values": np.ones((rows, 4), np.float64), "image_grid_thw": np.asarray(grids)}


def vision(pad: int) -> VisionPreprocessor:
    return VisionPreprocessor(FakeProcessor(), image_pad_id=pad, merge_size=2)


def part(offset: int, length: int, data: bytes, fmt: str = "png") -> dict:
    return {"offset": offset, "length": length, "data": data, "format": fmt}


def decoded(tokens: list[int], images: list[dict] | None = None) -> dict:
    datum = {"tokens": tokens, "target_len": len(tokens) - 1, "target_tokens": tokens[1:]}
    if images:
        datum["images"] = images
    return {"model_id": "m", "seq_id": 1, "datums": [datum]}


def test_attach_fills_the_pad_and_the_vision_inputs():
    payload = decoded([1, P, P, 4], images=[part(offset=1, length=2, data=png(1, 2))])
    vision(pad=99).attach(payload)
    d = payload["datums"][0]
    assert d["tokens"] == [1, 99, 99, 4] and "images" not in d
    assert d["vision"]["image_grid_thw"] == [[1, 2, 4]] and d["vision"]["image_spans"] == [(1, 2)]
    assert d["vision"]["pixel_values"].dtype == np.float32 and d["vision"]["pixel_values"].shape == (8, 4)


def test_two_images_go_through_one_processor_call_in_order():
    preprocessor = vision(pad=99)
    images = [part(1, 2, png(1, 2)), part(4, 1, png(1, 1))]
    payload = decoded([1, P, P, 5, P, 6], images=images)
    preprocessor.attach(payload)
    assert preprocessor.image_processor.calls == [["RGB", "RGB"]]
    d = payload["datums"][0]
    assert d["tokens"] == [1, 99, 99, 5, 99, 6]
    assert d["vision"]["image_grid_thw"] == [[1, 2, 4], [1, 2, 2]]
    assert d["vision"]["image_spans"] == [(1, 2), (4, 1)]


def test_a_token_count_other_than_expected_tokens_is_refused():
    payload = decoded([1, P, P, P, 4], images=[part(offset=1, length=3, data=png(1, 2))])
    with pytest.raises(UserInputError, match=r"datum 0: image 0 is 2 tokens, expected_tokens 3"):
        vision(pad=99).attach(payload)
    assert "vision" not in payload["datums"][0]


def test_an_undecodable_image_is_refused():
    payload = decoded([1, P, 4], images=[part(offset=1, length=1, data=b"not an image")])
    with pytest.raises(UserInputError, match="datum 0: image 0"):
        vision(pad=99).attach(payload)


def test_a_pad_token_outside_the_image_runs_is_refused():
    payload = decoded([99, P, P, 4], images=[part(offset=1, length=2, data=png(1, 2))])
    with pytest.raises(UserInputError, match="datum 0: .*image pad"):
        vision(pad=99).attach(payload)


def test_a_text_datum_is_left_alone():
    payload = decoded([1, 2, 3])
    vision(pad=99).attach(payload)
    assert payload["datums"][0] == {"tokens": [1, 2, 3], "target_len": 2, "target_tokens": [2, 3]}


QWEN35_PROCESSOR = os.environ.get("MILES_TEST_QWEN35_PROCESSOR")


@pytest.mark.skipif(not QWEN35_PROCESSOR, reason="set MILES_TEST_QWEN35_PROCESSOR to a Qwen3.5 checkpoint dir")
def test_the_qwen35_processor_counts_tokens_as_its_grid():
    preprocessor = VisionPreprocessor.from_checkpoint(QWEN35_PROCESSOR)
    assert preprocessor.merge_size == 2
    image = png(64, 96)
    probe = preprocessor.image_processor(images=[Image.open(io.BytesIO(image)).convert("RGB")], return_tensors="np")
    count = int(np.prod(probe["image_grid_thw"][0])) // 4
    payload = decoded([1, *[P] * count, 2], images=[part(1, count, image)])
    preprocessor.attach(payload)
    d = payload["datums"][0]
    assert d["tokens"][1:-1] == [preprocessor.image_pad_id] * count
    assert d["vision"]["pixel_values"].shape[0] == int(np.prod(probe["image_grid_thw"][0]))


def test_attach_keeps_the_images_sha256_for_the_sample_registry():
    import hashlib

    data = png(1, 2)
    payload = decoded([1, P, P, 4], images=[part(offset=1, length=2, data=data)])
    vision(pad=99).attach(payload)
    assert payload["datums"][0]["image_sha256"] == [hashlib.sha256(data).hexdigest()]


def test_a_sample_prompt_gets_its_pads_data_uris_and_digests():
    import base64
    import hashlib

    data = png(1, 2)
    tokens, uris, digests = vision(pad=99).prompt([1, P, P, 4], [part(1, 2, data)])
    assert tokens == [1, 99, 99, 4] and digests == [hashlib.sha256(data).hexdigest()]
    assert uris == ["data:image/png;base64," + base64.b64encode(data).decode()]
    with pytest.raises(UserInputError, match="expected_tokens"):
        vision(pad=99).prompt([1, P, 4], [part(1, 1, data)])
    with pytest.raises(UserInputError, match="outside"):
        vision(pad=99).prompt([99, P, P], [part(1, 2, data)])


def test_the_pad_id_comes_from_the_checkpoint_config_when_it_names_one(tmp_path):
    from miles.tinker.server.vision import _config_image_token_id

    assert _config_image_token_id(str(tmp_path)) is None
    (tmp_path / "config.json").write_text('{"image_token_id": 248056}')
    assert _config_image_token_id(str(tmp_path)) == 248056
