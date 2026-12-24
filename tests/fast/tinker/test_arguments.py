from argparse import Namespace
from types import SimpleNamespace

import pytest

from miles.tinker.arguments import configure_tinker_args, validate_tinker_args


def _tinker_args(**overrides) -> Namespace:
    args = Namespace(
        train_backend="megatron",
        exclude_modules=None,
        target_modules=["attn"],
        use_dynamic_global_batch_size=False,
        delay_split_train_data_by_dp=False,
        save=None,
        save_hf=None,
        tinker_checkpoint_root="/checkpoints/tinker",
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


class TestTinkerBatchOwnership:
    def test_preprocessing_enables_command_sized_batches_before_config_slicing(self) -> None:
        """Tinker preprocessing enables dynamic command batches before immutable component configs are built."""
        args = _tinker_args()

        configure_tinker_args(args)

        assert args.use_dynamic_global_batch_size is True
        assert args.delay_split_train_data_by_dp is True
        assert args.tinker_lora_groups == ["attn"]
        assert args.target_modules == ["attn"]


class TestTinkerCheckpointOwnership:
    @pytest.mark.parametrize(
        "field,value,flag",
        [("save", "/ckpt", "--save"), ("save_hf", "/hf", "--save-hf")],
    )
    def test_trainer_driven_saves_are_rejected_instead_of_ignored(self, field: str, value, flag: str) -> None:
        """Trainer save flags are inert under the gateway, so accepting them would mislead."""
        with pytest.raises(AssertionError, match=flag):
            validate_tinker_args(_tinker_args(**{field: value}))

    def test_checkpoint_root_is_required(self) -> None:
        with pytest.raises(AssertionError, match="--tinker-checkpoint-root"):
            validate_tinker_args(_tinker_args(tinker_checkpoint_root=None))


class TestTinkerRouting:
    def test_routing_base_enables_rollout_routing_replay(self) -> None:
        args = _tinker_args(tinker_routing="40,8,256", tinker_routing_stats_epsilon=0.5,
                            use_rollout_routing_replay=False, rollout_routing_stats_epsilon=None)
        configure_tinker_args(args)
        assert args.use_rollout_routing_replay is True
        assert args.rollout_routing_stats_epsilon == 0.5

    def test_plain_base_changes_nothing(self) -> None:
        args = _tinker_args(tinker_routing=None, use_rollout_routing_replay=False)
        configure_tinker_args(args)
        assert args.use_rollout_routing_replay is False

    def test_stats_epsilon_needs_a_routing_base(self) -> None:
        with pytest.raises(AssertionError, match="--tinker-routing"):
            configure_tinker_args(_tinker_args(tinker_routing=None, tinker_routing_stats_epsilon=0.5))

    def test_bad_routing_shape_is_refused(self) -> None:
        with pytest.raises(ValueError, match="--tinker-routing"):
            configure_tinker_args(_tinker_args(tinker_routing="40,8"))


class TestTinkerRoutingShapeMatchesTheModel:
    @staticmethod
    def _checkpoint(tmp_path):
        import json

        from tests.fast.fixtures.qwen4_fixtures import load_qwen4_config

        (tmp_path / "config.json").write_text(json.dumps(load_qwen4_config()))
        return str(tmp_path)

    def _args(self, tmp_path, routing):
        return _tinker_args(tinker_routing=routing, tinker_routing_stats_epsilon=0.1, use_rollout_routing_replay=False,
                            rollout_routing_stats_epsilon=None, hf_checkpoint=self._checkpoint(tmp_path))

    def test_the_hf_config_shape_boots(self, tmp_path) -> None:
        args = self._args(tmp_path, "40,8,256")
        configure_tinker_args(args)
        assert args.use_rollout_routing_replay is True

    @pytest.mark.parametrize(
        "routing,field",
        [("48,8,256", "num_hidden_layers"), ("40,4,256", "num_experts_per_tok"), ("40,8,128", "num_experts")],
    )
    def test_a_shape_unlike_the_hf_config_is_refused(self, tmp_path, routing, field) -> None:
        with pytest.raises(ValueError, match=field):
            configure_tinker_args(self._args(tmp_path, routing))


MM_PROVIDER = "miles_plugins.models.qwen3_5.qwen3_5_mm_model_provider"


def _vision_args(**overrides) -> Namespace:
    values = dict(
        tinker_vision=True,
        megatron_to_hf_mode="raw",
        custom_model_provider_path=SimpleNamespace(path=MM_PROVIDER),
        qkv_format="thd",
        multimodal_token_space_processing=False,
    )
    return _tinker_args(**(values | overrides))


class TestTinkerVision:
    def test_a_vision_gateway_with_the_mm_provider_in_raw_mode_passes(self) -> None:
        validate_tinker_args(_vision_args())
        qwen4 = "miles_plugins.models.qwen3_8_next.model_provider.get_qwen3_8_next_mm_model_provider"
        validate_tinker_args(_vision_args(custom_model_provider_path=SimpleNamespace(path=qwen4)))
        # the text provider of the same family does not merge images
        text = "miles_plugins.models.qwen3_8_next.model_provider.get_qwen3_8_next_model_provider"
        with pytest.raises(AssertionError, match="get_qwen3_8_next_mm_model_provider"):
            validate_tinker_args(_vision_args(custom_model_provider_path=SimpleNamespace(path=text)))

    @pytest.mark.parametrize(
        "override, message",
        [
            ({"megatron_to_hf_mode": "bridge"}, "--megatron-to-hf-mode raw"),
            ({"custom_model_provider_path": None}, "qwen3_5_mm_model_provider"),
            ({"custom_model_provider_path": SimpleNamespace(path="m.other_provider")}, "qwen3_5_mm_model_provider"),
            ({"qkv_format": "bshd"}, "--qkv-format thd"),
        ],
    )
    def test_tinker_vision_needs_raw_mode_and_the_mm_provider(self, override, message) -> None:
        with pytest.raises(AssertionError, match=message):
            validate_tinker_args(_vision_args(**override))

    def test_tinker_vision_excludes_token_space_processing(self) -> None:
        with pytest.raises(AssertionError, match="--multimodal-token-space-processing"):
            validate_tinker_args(_vision_args(multimodal_token_space_processing=True))

    def test_a_text_gateway_needs_none_of_it(self) -> None:
        validate_tinker_args(_vision_args(tinker_vision=False, megatron_to_hf_mode="bridge", qkv_format="bshd"))
