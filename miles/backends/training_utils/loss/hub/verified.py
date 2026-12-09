"""A Tinker built-in loss on miner samples, verified in the same forward (Reliquary's Tinker mode).

The gateway marks the positions a miner drew (``draw_mask``, ``draw_keys``: the sample registry's content match);
the customer's datum is otherwise untouched. Before the customer's loss runs, on this forward's logits:

* the draw (``reliquary_gate.gate_batch``) gives v* and the verdict of every datum with drawn positions;
* at every drawn position the sampling logprob is the training forward's own (NaN, which the losses read as "the
  policy itself, detached": ratio 1), as in the hosted substitution loss: a miner's reported logprobs are never
  trusted and never reach the loss. A drawn position where v* is not the miner's token is substituted: the target
  becomes v*;
* a rejected datum (match floor, gap tolerance, final-EOS gap) gets a zero loss mask: it trains nothing;
* a datum with no drawn position (the customer's own tokens) is trained as given, never verified.

The verdicts come back per datum (``drawn``, ``gate``, ``vstar``, ``match``, ``gap``...), for the customer and for the
miners' pay: on drawn positions the loss is on-policy (ratio 1, no clipping), whatever the customer's loss config.
"""
from __future__ import annotations

import torch

from miles.backends.training_utils.loss.hub import reliquary_gate as rg
from miles.backends.training_utils.loss.hub import tinker_losses as tl
from miles.tinker.core.types import SUBSTITUTED_LOSS_FNS, VERIFIED_LOSS_FNS

VERIFIABLE_LOSSES = VERIFIED_LOSS_FNS


def has_drawn_positions(batch) -> bool:
    masks = batch.get("draw_mask")
    return bool(masks) and any(any(float(v) > 0 for v in mask) for mask in masks)


def verified(inner, *, substitute: bool = True):
    """``inner`` (a built-in Tinker loss) behind the verification; a batch without drawn positions goes straight
    through. ``substitute`` False (cross_entropy): the targets stay the miner's, only rejected rows are dropped (the
    weights of the SDK's custom-loss backward are the client's gradient on those very tokens)."""

    def loss_function(args, batch, logits, sum_of_sample_mean):
        if not has_drawn_positions(batch):
            return inner(args, batch, logits, sum_of_sample_mean)
        config = batch.get("loss_fn_config") or {}
        per, verdicts = rg.gate_batch(args, batch, logits, config)
        drawn = [torch.as_tensor(list(mask), device=out["vstar"].device) > 0
                 for mask, out in zip(batch["draw_mask"], per, strict=True)]
        # a datum the miners did not sample is the customer's own: never refused
        verdicts = [(True, *v[1:]) if not bool(d.any()) else v for v, d in zip(verdicts, drawn, strict=True)]
        local_drawn = tl._local_response_values(
            args, batch, [d.to(torch.float32) for d in drawn]) if substitute else None

        checked = dict(batch)
        if substitute:
            checked["target_tokens"] = [out["vstar"].tolist() for out in per]
            checked["rollout_log_probs"] = [
                torch.where(s.to(device=torch.as_tensor(lp).device) > 0,
                            torch.full_like(torch.as_tensor(lp, dtype=torch.float32), float("nan")),
                            torch.as_tensor(lp, dtype=torch.float32))
                for lp, s in zip(batch["rollout_log_probs"], local_drawn, strict=True)
            ]
        checked["loss_masks"] = [
            mask if verdict[0] else torch.zeros_like(torch.as_tensor(mask))
            for mask, verdict in zip(batch["loss_masks"], verdicts, strict=True)
        ]
        loss, log = inner(args, checked, logits, sum_of_sample_mean)
        rg.attach_gate_outputs(log, batch, per, verdicts)
        _attach_drawn(log, batch)
        return loss, log

    loss_function.__name__ = f"verified_{getattr(inner, '__name__', 'loss')}"
    return loss_function


def _attach_drawn(log: dict, batch) -> None:
    """``drawn`` per datum: 1 where the position is a miner's draw (verified; ``match`` 0 there = substituted by
    ``vstar``), 0 on the customer's own tokens. The customer sees exactly what it trained on."""
    by_index = dict(zip((int(i) for i in batch["sample_indices"]), batch["draw_mask"]))
    for output in log.get("per_datum") or []:
        output["drawn"] = torch.as_tensor([float(v) for v in by_index[int(output["sample_index"])]])
