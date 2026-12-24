"""Which rotary row the QSA indexer reads for each query and each compressed key.

Plain RoPE: Megatron's table is indexed by position in the sequence. mRoPE: the attention gets one row per packed
token (its t/h/w frequencies), so a query reads its own token's row and a compressed key its block's first token's
row, as HF Qwen4's indexer rotates a key group with its first token's cos/sin.
"""

import torch
from torch import Tensor


def indexer_rope_rows(
    positions: Tensor, block_local: Tensor, compress_ratio: int, block_first_token: Tensor | None, per_token: bool
) -> tuple[Tensor, Tensor]:
    """(query rows ``[T]``, block rows ``[B]``). ``block_first_token``: packed index of each block's first token
    (None for one unpacked sequence, where it is ``block_local * compress_ratio``)."""
    if not per_token:
        return positions, block_local * compress_ratio
    rows = torch.arange(positions.numel(), device=positions.device)
    return rows, block_local * compress_ratio if block_first_token is None else block_first_token


def materialized_mrope(rotary_pos_emb: Tensor, mrope_section) -> Tensor:
    """The attention's mRoPE as one row per token, ``[seq, 1, 1, rotary_dim]``.

    Megatron hands the layers either that form or, under fused mRoPE, the raw per-axis frequencies
    ``[3, 1, seq, rotary_dim / 2]``; the raw form is interleaved here as Megatron's ``_apply_interleaved_mrope`` and
    HF Qwen4's ``recomposition_frequencies`` do (T everywhere, H at 1::3, W at 2::3 within their sections)."""
    if rotary_pos_emb.dim() != 4 or rotary_pos_emb.shape[0] != 3 or rotary_pos_emb.shape[2] == 1:
        return rotary_pos_emb
    if rotary_pos_emb.shape[1] != 1:
        raise ValueError(f"packed mRoPE has batch 1, got raw frequencies {tuple(rotary_pos_emb.shape)}")
    freqs = rotary_pos_emb[0, 0].clone()
    for axis, offset in ((1, 1), (2, 2)):
        rows = slice(offset, int(mrope_section[axis]) * 3, 3)
        freqs[..., rows] = rotary_pos_emb[axis, 0, :, rows]
    return torch.cat((freqs, freqs), dim=-1)[:, None, None, :]
