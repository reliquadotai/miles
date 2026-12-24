"""Qwen3.5 / Qwen4 image preprocessing on the gateway (``--tinker-vision``).

Each image datum's placeholder runs get the image pad id; its images become
the processor's pixel values and grids, checked against expected_tokens. A
sample prompt gets the same pad ids and its images as data URIs for the miners."""

import base64
import hashlib
import io
import json
import math
import os

import numpy as np

from miles.tinker.core.types import UserInputError

IMAGE_PAD_TOKEN = "<|image_pad|>"


def decode_rgb(data: bytes):
    """As the reference forward decodes a signed image: PIL, converted to RGB."""
    from PIL import Image

    image = Image.open(io.BytesIO(data))
    image.load()
    return image.convert("RGB")


class VisionPreprocessor:
    def __init__(self, image_processor, *, image_pad_id: int, merge_size: int):
        self.image_processor = image_processor
        self.image_pad_id = image_pad_id
        self.merge_size = merge_size

    @classmethod
    def from_checkpoint(cls, path: str) -> "VisionPreprocessor":
        """The pad id from the config's ``image_token_id`` (Qwen4's processor is remote code), else the tokenizer."""
        from transformers import AutoImageProcessor

        image_processor = AutoImageProcessor.from_pretrained(path)
        image_pad_id = _config_image_token_id(path)
        if image_pad_id is None:
            from transformers import AutoProcessor

            tokenizer = AutoProcessor.from_pretrained(path).tokenizer
            image_pad_id = tokenizer.convert_tokens_to_ids(IMAGE_PAD_TOKEN)
            if not isinstance(image_pad_id, int) or image_pad_id == tokenizer.unk_token_id:
                raise ValueError(f"{path}: the tokenizer has no {IMAGE_PAD_TOKEN} token")
        return cls(image_processor, image_pad_id=image_pad_id, merge_size=image_processor.merge_size)

    def prompt(self, tokens: list[int], images: list[dict]) -> tuple[list[int], list[str], list[str]]:
        """A sample prompt: (tokens with the pad id in each run, images as data URIs, their sha256), checked as a
        datum is, so a miner's engine gets the token counts its processor makes."""
        tokens, _ = self._prepare(0, {"tokens": tokens, "images": images})
        uris = [f"data:image/{image['format']};base64,{base64.b64encode(image['data']).decode()}" for image in images]
        return tokens, uris, image_digests(images)

    def attach(self, payload: dict) -> None:
        """Every image datum: pad ids in its runs, ``vision`` inputs; all or nothing."""
        prepared = {
            index: self._prepare(index, datum) for index, datum in enumerate(payload["datums"]) if datum.get("images")
        }
        for index, (tokens, vision) in prepared.items():
            datum = payload["datums"][index]
            datum["image_sha256"] = image_digests(datum.pop("images"))
            datum["tokens"] = tokens
            datum["vision"] = vision

    def _prepare(self, index: int, datum: dict) -> tuple[list[int], dict]:
        images = datum["images"]
        if self.image_pad_id in datum["tokens"]:
            raise UserInputError(f"datum {index}: the image pad token appears outside its image runs")
        decoded = []
        for number, image in enumerate(images):
            try:
                decoded.append(decode_rgb(image["data"]))
            except Exception as error:
                raise UserInputError(f"datum {index}: image {number} does not decode: {error}") from None
        try:
            processed = self.image_processor(images=decoded, return_tensors="np")
        except Exception as error:
            raise UserInputError(f"datum {index}: the image processor refused its images: {error}") from None
        grids = np.asarray(processed["image_grid_thw"]).astype(np.int64).tolist()
        tokens = list(datum["tokens"])
        for number, (image, grid) in enumerate(zip(images, grids, strict=True)):
            count = math.prod(grid) // self.merge_size**2
            if count != image["length"]:
                raise UserInputError(
                    f"datum {index}: image {number} is {count} tokens, expected_tokens {image['length']}"
                )
            tokens[image["offset"] : image["offset"] + image["length"]] = [self.image_pad_id] * image["length"]
        vision = {
            "pixel_values": np.asarray(processed["pixel_values"], dtype=np.float32),
            "image_grid_thw": grids,
            "image_spans": [(image["offset"], image["length"]) for image in images],
        }
        return tokens, vision


def image_digests(images: list[dict]) -> list[str]:
    """What binds a sample to a datum's images: the sha256 of each image's bytes, in order."""
    return [hashlib.sha256(image["data"]).hexdigest() for image in images]


def _config_image_token_id(path: str) -> int | None:
    try:
        with open(os.path.join(path, "config.json"), encoding="utf-8") as config:
            value = json.load(config).get("image_token_id")
    except (OSError, ValueError):
        return None
    return value if isinstance(value, int) and not isinstance(value, bool) else None
