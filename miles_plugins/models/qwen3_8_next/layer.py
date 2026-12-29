"""Qwen3.8-Next transformer layer: Megatron's hyper-connection layer, releasing its MLP-norm offload manager."""

from megatron.core.transformer.transformer_layer import HyperConnectionTransformerLayer


class Qwen38NextTransformerLayer(HyperConnectionTransformerLayer):
    """Drops ``mlp_norm_manager`` once the MLP's hyper-connection post-processing has run, as ``TransformerLayer``
    does after its own MLP.

    The manager holds the MLP input. Left on the layer, that tensor's autograd graph keeps the layer's input and the
    input's gradient alive until the layer's next forward: under per-layer recompute every layer's input, MLP input and
    input gradient stayed live through the whole backward (about 1.4 MB per token on Qwen4-35B-A3B, 44 GB per card at
    56k tokens).
    """

    def _forward_post_mlp_with_fused_hyper_connection(self, *args, **kwargs):
        try:
            return super()._forward_post_mlp_with_fused_hyper_connection(*args, **kwargs)
        finally:
            self.mlp_norm_manager = None
