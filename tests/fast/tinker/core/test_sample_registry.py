"""Miner samples found again in a tenant's datums by content (``core/sample_registry.py``)."""

import pytest

from miles.tinker.core.sample_registry import SampleRegistry


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _registry(**kw):
    clock = Clock()
    return SampleRegistry(clock=clock, **kw), clock


def test_single_turn_datum_marks_the_completion_targets():
    reg, _ = _registry()
    prompt, completion = [5, 6, 7], [10, 11, 12, 2]
    reg.register("a", "s1", prompt, completion, [101, 102, 103, 104], {"miner": "m"})
    keys, mask, matches = reg.draw_inputs("a", prompt + completion)
    # targets: j predicts token j + 1; the completion starts at token 3 -> target 2
    assert mask == [0, 0, 1, 1, 1, 1]
    assert keys == [0, 0, 101, 102, 103, 104]
    assert [(m.sample_id, m.target_start, m.length, m.meta) for m in matches] == [("s1", 2, 4, {"miner": "m"})]


def test_episode_finds_every_turn_and_leaves_observations_unverified():
    reg, _ = _registry()
    p1, c1 = [1, 2], [3, 4]
    obs = [9, 9]
    p2 = p1 + c1 + obs
    c2 = [5, 6, 7]
    reg.register("a", "t1", p1, c1, [11, 12])
    reg.register("a", "t2", p2, c2, [21, 22, 23])
    keys, mask, matches = reg.draw_inputs("a", p2 + c2)
    assert [m.sample_id for m in matches] == ["t1", "t2"]
    assert mask == [0, 1, 1, 0, 0, 1, 1, 1]
    assert keys[1:3] == [11, 12] and keys[5:] == [21, 22, 23]


def test_n_samples_of_one_prompt_pick_the_right_completion():
    reg, _ = _registry()
    reg.register("a", "x", [1, 2], [3, 3], [1, 1])
    reg.register("a", "y", [1, 2], [4, 4], [2, 2])
    _, _, matches = reg.draw_inputs("a", [1, 2, 4, 4])
    assert [m.sample_id for m in matches] == ["y"]


@pytest.mark.parametrize("tokens", [[1, 2, 3, 9], [1, 2, 3], [7, 2, 3, 4]], ids=["edited", "truncated", "other-prompt"])
def test_edited_or_foreign_tokens_are_not_a_match(tokens):
    reg, _ = _registry()
    reg.register("a", "s", [1, 2], [3, 4], [1, 2])
    _, mask, matches = reg.draw_inputs("a", tokens)
    assert matches == [] and not any(mask)


def test_tenants_are_isolated():
    reg, _ = _registry()
    reg.register("a", "s", [1, 2], [3, 4], [1, 2])
    assert reg.match("b", [1, 2, 3, 4]) == []
    reg.drop_tenant("a")
    assert reg.match("a", [1, 2, 3, 4]) == [] and len(reg) == 0


def test_entries_expire_and_are_bounded_per_tenant():
    reg, clock = _registry(ttl_s=10, max_per_tenant=2)
    reg.register("a", "old", [1], [2], [1])
    clock.t = 11
    assert reg.match("a", [1, 2]) == []
    reg.register("a", "s1", [1], [3], [1])
    reg.register("a", "s2", [1], [4], [1])
    reg.register("a", "s3", [1], [5], [1])  # evicts s1
    assert reg.match("a", [1, 3]) == []
    assert [m.sample_id for m in reg.match("a", [1, 5])] == ["s3"]
    assert len(reg) == 2


def test_one_key_per_completion_token():
    reg, _ = _registry()
    with pytest.raises(ValueError):
        reg.register("a", "s", [1], [2, 3], [1])


def test_each_span_carries_its_sample_temperature():
    reg, _ = _registry()
    reg.register("a", "t1", [1, 2], [3, 4], [11, 12], temperature=0.7)
    reg.register("a", "t2", [1, 2, 3, 4, 9], [5], [21])
    drawn = reg.draw_inputs("a", [1, 2, 3, 4, 9, 5])
    assert drawn.temperature == [1.0, 0.7, 0.7, 1.0, 1.0]


def test_an_image_sample_matches_only_a_datum_showing_the_same_images_before_it():
    reg, _ = _registry()
    p1, c1 = [1, 9, 9, 2], [3, 4]
    reg.register("a", "s1", p1, c1, [11, 12], images=["A"])
    assert [m.sample_id for m in reg.match("a", p1 + c1, ["A"])] == ["s1"]
    assert [m.sample_id for m in reg.match("a", p1 + c1 + [9, 5], ["A", "B"])] == ["s1"], "a later image is free"
    assert reg.match("a", p1 + c1, ["B"]) == [] and reg.match("a", p1 + c1) == []
    reg.register("a", "t1", [1, 2], [3], [7])
    assert [m.sample_id for m in reg.match("a", [1, 2, 3], ["A"])] == ["t1"], "a text sample needs no images"
