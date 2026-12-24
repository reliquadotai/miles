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
