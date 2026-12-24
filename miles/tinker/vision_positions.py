"""Qwen3.5 mRoPE positions of one sample, as HF ``Qwen3_5Model.get_rope_index``.

Text advances all three axes by one per token; an image takes a (t, h, w) grid
of positions from the current one, then advances it by its longer merged side.
Each image span is positioned on its own grid, even when two spans touch."""

import torch


def mrope_positions(
    num_tokens: int, image_spans: list[tuple[int, int]], image_grid_thw: list[list[int]], merge_size: int
) -> torch.LongTensor:
    """[num_tokens, 3] (t, h, w) positions; spans are (offset, length) in token order."""
    if len(image_spans) != len(image_grid_thw):
        raise ValueError(f"{len(image_spans)} image spans, {len(image_grid_thw)} image grids")
    parts = []
    pos = 0
    cursor = 0
    for index, ((offset, length), (t, h, w)) in enumerate(zip(image_spans, image_grid_thw, strict=True)):
        gh, gw = h // merge_size, w // merge_size
        if offset < cursor or offset + length > num_tokens or length != t * gh * gw:
            raise ValueError(
                f"image {index}: span ({offset}, {length}) does not fit grid {[t, h, w]} "
                f"in {num_tokens} tokens after position {cursor}"
            )
        text = offset - cursor
        parts.append((pos + torch.arange(text)).unsqueeze(1).expand(text, 3))
        pos += text
        image = torch.stack(
            [
                torch.arange(t).repeat_interleave(gh * gw),
                torch.arange(gh).repeat_interleave(gw).repeat(t),
                torch.arange(gw).repeat(gh * t),
            ],
            dim=1,
        )
        parts.append(pos + image)
        pos += max(h, w) // merge_size
        cursor = offset + length
    tail = num_tokens - cursor
    parts.append((pos + torch.arange(tail)).unsqueeze(1).expand(tail, 3))
    return torch.cat(parts).long().contiguous()
