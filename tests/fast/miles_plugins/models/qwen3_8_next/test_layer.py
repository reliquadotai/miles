import pytest
import torch
from megatron.core.transformer.transformer_layer import HyperConnectionTransformerLayer

from miles_plugins.models.qwen3_8_next.layer import Qwen38NextTransformerLayer


def _layer_with_manager() -> Qwen38NextTransformerLayer:
    layer = object.__new__(Qwen38NextTransformerLayer)
    torch.nn.Module.__init__(layer)
    layer.mlp_norm_manager = object()
    return layer


class TestMlpNormManagerRelease:
    def test_the_manager_is_dropped_after_the_mlp(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The MLP input the manager holds must not outlive the MLP (it pins the layer input and its gradient)."""
        monkeypatch.setattr(
            HyperConnectionTransformerLayer, "_forward_post_mlp_with_fused_hyper_connection", lambda self, x: x + 1
        )
        layer = _layer_with_manager()

        assert layer._forward_post_mlp_with_fused_hyper_connection(1) == 2
        assert layer.mlp_norm_manager is None

    def test_the_manager_is_dropped_when_the_mlp_post_processing_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fail(self, x):
            raise RuntimeError("boom")

        monkeypatch.setattr(HyperConnectionTransformerLayer, "_forward_post_mlp_with_fused_hyper_connection", fail)
        layer = _layer_with_manager()

        with pytest.raises(RuntimeError, match="boom"):
            layer._forward_post_mlp_with_fused_hyper_connection(1)
        assert layer.mlp_norm_manager is None
