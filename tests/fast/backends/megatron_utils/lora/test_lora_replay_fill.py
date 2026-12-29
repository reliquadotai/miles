"""A LoRA work unit fills the rollout replay data and runs the pass at the replay stages -- no GPU, no Megatron."""

import ast
import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from miles.utils import replay_base

_ROOT = Path(__file__).resolve().parents[5]


def _stub(monkeypatch, name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    monkeypatch.setitem(sys.modules, name, module)


def _load(monkeypatch, name, relative):
    spec = importlib.util.spec_from_file_location(name, _ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def unit(monkeypatch):
    """lora/model.py over stubbed Megatron; records fill_replay_data calls and the stage each pass sees."""
    for m in replay_base.all_replay_managers:
        monkeypatch.setattr(m, "replays", [SimpleNamespace(clear=lambda: None)])
        monkeypatch.setattr(m, "stage", "fallthrough")
        monkeypatch.setattr(m, "enabled", False)
        monkeypatch.setattr(m, "stats_epsilon", None)
        monkeypatch.setattr(m, "register_replay_list_func", object())

    events = []
    group = SimpleNamespace(rank=0, size=1)
    state = SimpleNamespace(tp=group, cp=group, is_pp_last_stage=True)
    _stub(monkeypatch, "megatron.core.distributed", DistributedDataParallel=object)
    _stub(monkeypatch, "miles.backends.training_utils.parallel", get_parallel_state=lambda: state)
    _stub(monkeypatch, "miles.backends.training_utils.data.context_parallel", slice_with_cp=None)
    _stub(monkeypatch, "miles.backends.megatron_utils.lora.bridge_adapter_slots", BridgeAdapterSlots=object)

    @contextmanager
    def accumulate_gradients(model):
        yield

    _stub(
        monkeypatch,
        "miles.backends.megatron_utils.lora.optimizer",
        SlotOptimizer=object,
        accumulate_gradients=accumulate_gradients,
        step_slot_optimizers=None,
    )

    def run_forward_backward_pass(*args, forward_only=False, **kwargs):
        events.append(("pass", forward_only, [m.stage for m in replay_base.all_replay_managers]))
        return [{"per_datum": []}]

    _stub(
        monkeypatch,
        "miles.backends.megatron_utils.model",
        run_forward_backward_pass=run_forward_backward_pass,
        setup_train_iteration_config=lambda *args, **kwargs: SimpleNamespace(),
    )
    iterator = SimpleNamespace(reset=lambda: None)
    _stub(
        monkeypatch,
        "miles.backends.training_utils.data.rollout",
        get_data_iterator=lambda args, model, rollout_data: ([iterator], [1]),
    )
    _stub(monkeypatch, "miles.backends.training_utils.metrics.log_utils", aggregate_train_losses=lambda *a: {})
    _stub(
        monkeypatch,
        "miles.utils.dumper_utils",
        DumperMegatronUtil=lambda *args, **kwargs: SimpleNamespace(finalize=lambda model: None),
        DumperPhase=SimpleNamespace(FWD_BWD="fwd_bwd"),
    )

    replay_data = _load(
        monkeypatch, "miles.backends.training_utils.replay.data", "miles/backends/training_utils/replay/data.py"
    )
    monkeypatch.setattr(replay_data, "fill_replay_data", lambda **kwargs: events.append(("fill", kwargs)))
    model = _load(monkeypatch, "lora_model_under_test", "miles/backends/megatron_utils/lora/model.py")
    return model, events


def _args(**flags):
    flags = {"use_rollout_routing_replay": False, "use_rollout_indexer_replay": False, **flags}
    return SimpleNamespace(backend=SimpleNamespace(), **flags)


def _run(model, args, forward_only=False):
    rollout_data = {"tokens": [[1, 2, 3]], "rollout_routed_experts": [object()]}
    return model.run_forward_backward(args, 0, [], None, rollout_data, forward_only=forward_only)


def _check_routing_fill_then_pass(events, stage):
    fills = [e for e in events if e[0] == "fill"]
    assert [e[0] for e in events] == ["fill", "pass"], "filled once, before the pass"
    kwargs = fills[0][1]
    assert kwargs["data_key"] == "rollout_routed_experts"
    assert kwargs["sequence_first"] is True
    assert kwargs["replay_list"] is replay_base.routing_replay_manager.replays
    assert kwargs["register_replay_list_func"] is replay_base.routing_replay_manager.register_replay_list_func
    assert kwargs["routing_stats"] is True
    assert events[1][2] == [stage] * len(replay_base.all_replay_managers)
    assert all(m.stage == "fallthrough" for m in replay_base.all_replay_managers), "stage restored"


def test_work_unit_fills_routing_replay(unit):
    model, events = unit
    replay_base.routing_replay_manager.stats_epsilon = 0.5
    _run(model, _args(use_rollout_routing_replay=True))
    _check_routing_fill_then_pass(events, "replay_backward")


def test_forward_only_fills_routing_replay(unit):
    model, events = unit
    replay_base.routing_replay_manager.stats_epsilon = 0.5
    _run(model, _args(use_rollout_routing_replay=True), forward_only=True)
    _check_routing_fill_then_pass(events, "replay_forward")


def test_work_unit_fills_each_rollout_replay_manager(unit):
    model, events = unit
    _run(model, _args(use_rollout_routing_replay=True, use_rollout_indexer_replay=True))
    fills = [e[1] for e in events if e[0] == "fill"]
    assert [(f["data_key"], f["sequence_first"], f["routing_stats"]) for f in fills] == [
        ("rollout_routed_experts", True, False),
        ("rollout_indexer_topk", False, False),
    ]


def test_work_unit_clears_the_replays_after_the_pass(unit):
    model, events = unit
    cleared = []
    for m in replay_base.all_replay_managers:
        m.enabled = True
        m.replays = [SimpleNamespace(clear=lambda name=m.name: cleared.append(name))]
    _run(model, _args(use_rollout_routing_replay=True))
    assert cleared == [m.name for m in replay_base.all_replay_managers]


def test_plain_work_unit_does_not_fill(unit):
    model, events = unit
    _run(model, _args())
    assert events == [("pass", False, ["fallthrough"] * len(replay_base.all_replay_managers))]


def test_replay_actor_registers_moe_list():
    """MultiLoRATrainRayActor inherits init, which registers the MoE replay list on the routing manager."""
    backends = _ROOT / "miles/backends/megatron_utils"
    lora_actor = ast.parse((backends / "lora/actor.py").read_text())
    (lora_cls,) = [n for n in lora_actor.body if isinstance(n, ast.ClassDef) and n.name == "MultiLoRATrainRayActor"]
    assert [b.id for b in lora_cls.bases if isinstance(b, ast.Name)] == ["MegatronTrainRayActor"]
    assert "init" not in {n.name for n in lora_cls.body if isinstance(n, ast.FunctionDef)}

    actor = ast.parse((backends / "actor.py").read_text())
    (actor_cls,) = [n for n in actor.body if isinstance(n, ast.ClassDef) and n.name == "MegatronTrainRayActor"]
    (init,) = [n for n in actor_cls.body if isinstance(n, ast.FunctionDef) and n.name == "init"]
    assigned = {
        (ast.unparse(t), ast.unparse(n.value)) for n in ast.walk(init) if isinstance(n, ast.Assign) for t in n.targets
    }
    assert ("routing_replay_manager.register_replay_list_func", "register_replay_list_moe") in assigned
    assert ("routing_replay_manager.stats_epsilon", "self.args.rollout_routing_stats_epsilon") in assigned


def _enable_routing_replay(monkeypatch):
    # host-side record, without pinned memory
    monkeypatch.setattr(replay_base, "current_platform", SimpleNamespace(dynamic_shapes=False))
    manager = replay_base.routing_replay_manager
    manager.enabled = True
    manager.replays = [replay_base.Replay()]
    return manager.replays[0]


def test_a_failed_fill_clears_the_replays_for_the_next_unit(unit, monkeypatch):
    model, events = unit
    replay = _enable_routing_replay(monkeypatch)
    replay_data = sys.modules["miles.backends.training_utils.replay.data"]

    def fill_then_fail(**kwargs):
        kwargs["replay_list"][0].record(torch.zeros(2, 1))
        raise AssertionError("shape mismatch")

    monkeypatch.setattr(replay_data, "fill_replay_data", fill_then_fail)
    with pytest.raises(AssertionError, match="shape mismatch"):
        _run(model, _args(use_rollout_routing_replay=True))
    assert replay.top_indices_list == [] and replay.forward_index == 0
    assert all(m.stage == "fallthrough" for m in replay_base.all_replay_managers)

    seen = []

    def fill(**kwargs):
        seen.append(len(kwargs["replay_list"][0].top_indices_list))
        kwargs["replay_list"][0].record(torch.ones(2, 1))

    monkeypatch.setattr(replay_data, "fill_replay_data", fill)
    _run(model, _args(use_rollout_routing_replay=True))
    assert seen == [0], "the next unit fills an empty replay list"


def test_a_failed_pass_clears_the_replays(unit, monkeypatch):
    model, events = unit
    replay = _enable_routing_replay(monkeypatch)
    replay_data = sys.modules["miles.backends.training_utils.replay.data"]
    def fill(**kwargs):
        kwargs["replay_list"][0].record(torch.ones(2, 1))

    monkeypatch.setattr(replay_data, "fill_replay_data", fill)

    def failing_pass(*args, **kwargs):
        assert len(replay.top_indices_list) == 1
        raise RuntimeError("pass failed")

    monkeypatch.setattr(model, "run_forward_backward_pass", failing_pass)
    with pytest.raises(RuntimeError, match="pass failed"):
        _run(model, _args(use_rollout_routing_replay=True))
    assert replay.top_indices_list == []
    assert all(m.stage == "fallthrough" for m in replay_base.all_replay_managers)


def test_routing_over_rows_slices_each_datum(unit):
    model, _ = unit
    # thd: datums of 3 and 4 tokens packed in order, then pad; a datum has total_length - 1 rows
    stats = torch.tensor([1, 2, 0, 3, 4, 5, 0, 0], dtype=torch.int32)
    assert [r.tolist() for r in model.routing_over_rows(stats, [3, 4], "thd")] == [[1, 2], [3, 4, 5]]
    # bshd: [S, B] with S = 4, B = 2
    stats = torch.tensor([[1, 5], [2, 6], [0, 7], [0, 0]], dtype=torch.int32).flatten()
    assert [r.tolist() for r in model.routing_over_rows(stats, [3, 4], "bshd")] == [[1, 2], [5, 6, 7]]


def _stats_unit(model, monkeypatch, microbatches, forward_only=False):
    """``microbatches``: (sample_indices, total_lengths, buffer) per microbatch, in pass order."""
    manager = replay_base.routing_replay_manager
    manager.stats_epsilon = 0.5

    def run_pass(*args, after_forward=None, **kwargs):
        per_datum = []
        for indices, lengths, buffer in microbatches:
            manager.stats_buffer = None if buffer is None else torch.tensor(buffer, dtype=torch.int32)
            if after_forward is not None:
                after_forward({"sample_indices": indices, "total_lengths": lengths})
            per_datum.append({"per_datum": [{"sample_index": i} for i in reversed(indices)]})
        return per_datum

    monkeypatch.setattr(model, "run_forward_backward_pass", run_pass)
    args = _args(use_rollout_routing_replay=True)
    args.qkv_format = "thd"
    result = _run(model, args, forward_only=forward_only)
    assert manager.stats_buffer is None, "reset after the unit"
    return result["per_datum"]


def test_work_unit_returns_routing_over_per_datum(unit, monkeypatch):
    model, _ = unit
    per_datum = _stats_unit(model, monkeypatch, [([4, 7], [3, 4], [1, 2, 0, 3, 4, 5, 0, 0])])
    assert {o["sample_index"]: o["routing_over"].tolist() for o in per_datum} == {4: [1, 2], 7: [3, 4, 5]}


def test_each_microbatch_gives_its_datums_their_own_counts(unit, monkeypatch):
    model, _ = unit
    per_datum = _stats_unit(model, monkeypatch, [
        ([0, 2], [3, 2], [1, 2, 0, 6, 0, 0, 0, 0]),
        ([1, 3], [4, 3], [3, 4, 5, 0, 7, 8, 0, 0]),
    ])
    assert {o["sample_index"]: o["routing_over"].tolist() for o in per_datum} == {
        0: [1, 2], 2: [6], 1: [3, 4, 5], 3: [7, 8]}


def test_forward_only_returns_the_same_routing_over(unit, monkeypatch):
    """The gateway runs the forward alone for a datum with a zero gradient, and still reads its routing stats."""
    model, _ = unit
    per_datum = _stats_unit(model, monkeypatch, [([4, 7], [3, 4], [1, 2, 0, 3, 4, 5, 0, 0])], forward_only=True)
    assert {o["sample_index"]: o["routing_over"].tolist() for o in per_datum} == {4: [1, 2], 7: [3, 4, 5]}


def test_a_replayed_forward_without_stats_warns_once_per_work_unit(unit, monkeypatch, caplog):
    import logging

    model, _ = unit
    with caplog.at_level(logging.WARNING):
        per_datum = _stats_unit(model, monkeypatch, [([0], [3], None), ([1], [3], None)])
        assert all("routing_over" not in o for o in per_datum)
        warned = [r for r in caplog.records if "routing stats" in r.getMessage()]
        assert len(warned) == 1, "one warning for the unit, not one per microbatch"
        _stats_unit(model, monkeypatch, [([0], [3], None)])
    assert len([r for r in caplog.records if "routing stats" in r.getMessage()]) == 2
