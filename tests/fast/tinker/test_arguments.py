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
