"""Qwen3.5 image preprocessing on the gateway (``--tinker-vision``).

Each image datum's placeholder runs get the image pad id; its images become
the processor's pixel values and grids, checked against expected_tokens."""

import io
import math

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
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(path)
        image_pad_id = processor.tokenizer.convert_tokens_to_ids(IMAGE_PAD_TOKEN)
        if not isinstance(image_pad_id, int) or image_pad_id == processor.tokenizer.unk_token_id:
            raise ValueError(f"{path}: the tokenizer has no {IMAGE_PAD_TOKEN} token")
        return cls(
            processor.image_processor, image_pad_id=image_pad_id, merge_size=processor.image_processor.merge_size
        )

    def attach(self, payload: dict) -> None:
        """Every image datum: pad ids in its runs, ``vision`` inputs; all or nothing."""
        prepared = {
            index: self._prepare(index, datum) for index, datum in enumerate(payload["datums"]) if datum.get("images")
        }
        for index, (tokens, vision) in prepared.items():
            datum = payload["datums"][index]
            del datum["images"]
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
