"""mRoPE positions from image grids, as HF Qwen3.5 get_rope_index."""

from functools import partial
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from miles.tinker.vision_positions import mrope_positions  # noqa: E402


def test_text_only_positions_are_arange_on_three_axes():
    assert mrope_positions(5, [], [], 2).tolist() == [[i, i, i] for i in range(5)]


def test_one_image_between_text():
    p = mrope_positions(2 + 4 + 1, [(2, 4)], [[1, 4, 4]], 2)
    assert p.dtype == torch.long and p.shape == (7, 3)
    assert p[:2].tolist() == [[0, 0, 0], [1, 1, 1]]
    assert p[2:6].tolist() == [[2, 2, 2], [2, 2, 3], [2, 3, 2], [2, 3, 3]]
    assert p[6].tolist() == [4, 4, 4]


def test_a_wide_image_advances_by_its_longer_side():
    p = mrope_positions(1 + 6 + 1, [(1, 6)], [[1, 2, 12]], 2)
    assert p[1:7, 2].tolist() == [1, 2, 3, 4, 5, 6] and p[1:7, 1].tolist() == [1] * 6
    assert p[7].tolist() == [7, 7, 7]


def test_a_span_length_other_than_the_grid_is_refused():
    with pytest.raises(ValueError, match="image 0"):
        mrope_positions(8, [(1, 3)], [[1, 4, 4]], 2)


def test_a_span_past_the_end_is_refused():
    with pytest.raises(ValueError, match="image 0"):
        mrope_positions(4, [(2, 4)], [[1, 4, 4]], 2)


def test_adjacent_images_get_one_grid_each():
    p = mrope_positions(1 + 4 + 4, [(1, 4), (5, 4)], [[1, 4, 4], [1, 4, 4]], 2)
    assert p[1:5].tolist() == [[1, 1, 1], [1, 1, 2], [1, 2, 1], [1, 2, 2]]
    assert p[5:9].tolist() == [[3, 3, 3], [3, 3, 4], [3, 4, 3], [3, 4, 4]]


def test_matches_hf_get_rope_index_on_separated_images():
    hf = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    grids = [[1, 4, 6], [1, 8, 4]]
    runs = [3, 1 * 2 * 3, 2, 1 * 4 * 2, 5]  # text, image A, text, image B, text
    kinds = [0, 1, 0, 1, 0]
    token_types = torch.tensor([[kind for kind, run in zip(kinds, runs, strict=True) for _ in range(run)]])
    spans = [(3, 6), (11, 8)]
    model = SimpleNamespace(config=SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2)))
    model.get_vision_position_ids = partial(hf.Qwen3_5Model.get_vision_position_ids, model)
    hf_positions, _ = hf.Qwen3_5Model.get_rope_index(
        model, torch.zeros_like(token_types), token_types, torch.tensor(grids)
    )
    ours = mrope_positions(sum(runs), spans, grids, 2)
    assert torch.equal(ours, hf_positions[:, 0].T)


def test_matches_hf_qwen4_get_rope_index_on_separated_images():
    hf = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    grids = [[1, 4, 6], [1, 8, 4]]
    runs = [3, 1 * 2 * 3, 2, 1 * 4 * 2, 5]
    kinds = [0, 1, 0, 1, 0]
    token_types = torch.tensor([[kind for kind, run in zip(kinds, runs, strict=True) for _ in range(run)]])
    spans = [(3, 6), (11, 8)]
    model = SimpleNamespace(config=SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2)))
    model.get_vision_position_ids = partial(hf.Qwen4MoeModel.get_vision_position_ids, model)
    hf_positions, _ = hf.Qwen4MoeModel.get_rope_index(
        model, torch.zeros_like(token_types), token_types, torch.tensor(grids)
    )
    assert torch.equal(mrope_positions(sum(runs), spans, grids, 2), hf_positions[:, 0].T)
