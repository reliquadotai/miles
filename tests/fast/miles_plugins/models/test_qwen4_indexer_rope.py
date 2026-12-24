"""The QSA indexer's rotary rows: a position table under plain RoPE, one row per packed token under mRoPE."""

import torch

from miles_plugins.models.qwen3_8_next.ops.indexer_rope import indexer_rope_rows


def test_plain_rope_reads_the_table_by_position_and_a_block_at_its_first_position():
    positions = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2])
    block_local = torch.tensor([0, 1, 2, 0, 1])
    q, k = indexer_rope_rows(positions, block_local, 2, torch.tensor([0, 2, 4, 5, 7]), per_token=False)
    assert q.tolist() == positions.tolist() and k.tolist() == [0, 2, 4, 0, 2]


def test_mrope_reads_each_tokens_own_row_and_a_block_its_first_tokens_row():
    # two packed sequences of 5 and 3 tokens, blocks of 2: the second sequence's rows follow the first's
    positions = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2])
    block_local = torch.tensor([0, 1, 2, 0, 1])
    q, k = indexer_rope_rows(positions, block_local, 2, torch.tensor([0, 2, 4, 5, 7]), per_token=True)
    assert q.tolist() == list(range(8)) and k.tolist() == [0, 2, 4, 5, 7]
    q, k = indexer_rope_rows(positions[:5], block_local[:3], 2, None, per_token=True)
    assert q.tolist() == [0, 1, 2, 3, 4] and k.tolist() == [0, 2, 4]


def test_text_rows_under_mrope_equal_the_table_rows():
    # a text token's mRoPE row is the table row at its position: per-token rows give the plain RoPE result
    table = torch.randn(16, 1, 1, 8)
    positions = torch.tensor([0, 1, 2, 3, 0, 1, 2])
    per_token = table[positions]
    block_local = torch.tensor([0, 1, 0, 1])
    q_plain, k_plain = indexer_rope_rows(positions, block_local, 2, torch.tensor([0, 2, 4, 6]), per_token=False)
    q_mrope, k_mrope = indexer_rope_rows(positions, block_local, 2, torch.tensor([0, 2, 4, 6]), per_token=True)
    assert torch.equal(table[q_plain], per_token[q_mrope]) and torch.equal(table[k_plain], per_token[k_mrope])
