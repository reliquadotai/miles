"""Translate gateway datums to trainer batches and sampling requests to SGLang."""

import asyncio
import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import TextIO

import httpx
import torch

from miles.backends.training_utils.checkpoint.adapter.commit import TENANT_FILENAME
from miles.backends.training_utils.checkpoint.adapter.commit import OwnershipError as AdapterOwnershipError
from miles.backends.training_utils.checkpoint.adapter.commit import (
    UncommittedAdapterDir,
    commit_adapter_dir,
    delete_adapter_dir,
    delete_retired_adapter_dirs,
    delete_unreferenced_adapter_dirs,
    format_sglang_lora_name,
    lock_checkpoint_root,
    resolve_adapter_dir,
    restore_retired_adapter_dir,
    tenant_digest,
    write_adapter_dir,
)
from miles.backends.training_utils.checkpoint.adapter.parametrization import (
    PARAMETRIZATION_FILENAME,
    read_parametrization,
)
from miles.ray.rollout.train_data_conversion import ROLLOUT_DATA_VALUE_SPEC
from miles.tinker.core.gate_ledger import record_step_verdicts
from miles.tinker.core.gate_window import GateWindow, step_gate_metrics
from miles.tinker.core.types import OwnershipError, UserInputError
from miles.tinker.routing import build_routing
from miles.tinker.core.utils import PRE_COMMIT_META_FILENAME, list_checkpoint_files
from miles.tinker.server.encoding import EXTRA_OUTPUTS
from miles.tinker.vision_positions import mrope_positions
from miles.utils import object_store
from miles.utils.http_utils import post
from miles.utils.lora.hf_lora_targets import GDN_IN_PROJ_COMPONENTS_BY_MODULE, HfLoraTargets
from miles.utils.lora.utils import matches_lora_target
from tinker.types.topk_logprobs import MASK_LOGPROB

# internal datum key -> trainer batch key
DATUM_TO_BATCH_KEYS = {
    "weights": "loss_weights",
    "advantages": "advantages",
    "sampling_logprobs": "rollout_log_probs",
    "draw_keys": "draw_keys",
    "draw_mask": "draw_mask",
    "draw_temperature": "draw_temperature",
    "sequence_ratio_mask": "sequence_ratio_mask",
    # int32 (len(tokens) - 1, layers, top_k), routing base only; not a loss input
    "rollout_routed_experts": "rollout_routed_experts",
}



def _judge_groups():
    """The reliquary_gate group judge, imported on first use (it needs the reliquary package)."""
    from miles.backends.training_utils.loss.hub.reliquary_gate import judge_groups

    return judge_groups

def _pad_to_dp_multiple(slot_datums: list, dp_size: int) -> list:
    """Equalize DP shares with zero-mask datums; their outputs are dropped after the loss pass."""
    remainder = len(slot_datums) % dp_size
    if remainder == 0:
        return slot_datums
    slot, datum = slot_datums[-1]
    filler = dict(datum) | {"padding": True}
    return slot_datums + [(slot, filler)] * (dp_size - remainder)


def _build_train_data(slot_datums: list, *, vision: bool = False, merge_size: int = 2) -> dict:
    """Miles response_lengths select label positions here, including prompt targets.

    ``vision``: every sample gets its mRoPE positions; image samples their tower inputs."""
    datums = [datum for _, datum in slot_datums]
    if not vision and any("vision" in datum for datum in datums):
        raise UserInputError("this gateway trains no images (start it with --tinker-vision)")
    train_data = {
        "tokens": [datum["tokens"] for datum in datums],
        "target_tokens": [datum["target_tokens"] for datum in datums],
        "loss_masks": [[0 if datum.get("padding") else 1] * datum["target_len"] for datum in datums],
        "response_lengths": [datum["target_len"] for datum in datums],
        "total_lengths": [len(datum["tokens"]) for datum in datums],
        "sample_indices": list(range(len(datums))),
        "adapter_slots": [slot for slot, _ in slot_datums],
        "dynamic_global_batch_size": len(datums),
    }
    for datum_key, batch_key in DATUM_TO_BATCH_KEYS.items():
        if datum_key in datums[0]:
            train_data[batch_key] = [datum[datum_key] for datum in datums]
    if "rollout_routed_experts" in train_data:
        # decoded here, one batch at a time; DP fillers share their datum's
        built = {}
        train_data["rollout_routed_experts"] = [
            built[id(v)] if id(v) in built else built.setdefault(id(v), build_routing(v))
            for v in train_data["rollout_routed_experts"]
        ]
    if vision:
        _add_vision_inputs(train_data, datums, merge_size)
    return train_data


def _add_vision_inputs(train_data: dict, datums: list[dict], merge_size: int) -> None:
    """The Qwen3.5 mm provider's inputs (raw mode): tower rows, their token positions, and mRoPE positions."""
    positions, multimodal = [], []
    for datum in datums:
        vision = datum.get("vision")
        spans = vision["image_spans"] if vision else []
        grids = vision["image_grid_thw"] if vision else []
        positions.append(mrope_positions(len(datum["tokens"]), spans, grids, merge_size))
        if vision is None:
            multimodal.append(None)
            continue
        multimodal.append(
            {
                "pixel_values": torch.as_tensor(vision["pixel_values"], dtype=torch.float32),
                "image_grid_thw": torch.tensor(grids, dtype=torch.long),
                "mm_image_positions": torch.cat(
                    [torch.arange(offset, offset + length, dtype=torch.long) for offset, length in spans]
                ),
            }
        )
    train_data["mrope_position_ids"] = positions
    # a text-only batch sends no tower inputs at all
    if any(entry is not None for entry in multimodal):
        train_data["multimodal_train_inputs"] = multimodal


def commit_adapter(root: str, name: str, written: UncommittedAdapterDir, overwrite: bool) -> None:
    """The gateway is the committer of every adapter dir under its checkpoint root."""
    commit_adapter_dir(Path(root), name, written, overwrite=overwrite)


def restore_retired_adapter(root: str, name: str, commit_id: str) -> bool:
    return restore_retired_adapter_dir(Path(root), name, commit_id)


def delete_retired_adapters(root: str) -> None:
    delete_retired_adapter_dirs(Path(root))


def take_checkpoint_root(checkpoint_root: str) -> TextIO:
    """Lock the root for this gateway, then recover every adapter root under it (``<model_id>/<kind>``)."""
    lock = lock_checkpoint_root(Path(checkpoint_root))
    for adapter_root in Path(checkpoint_root).glob("*/*"):
        if adapter_root.is_dir():
            delete_unreferenced_adapter_dirs(adapter_root)
    return lock


def _is_pre_commit_dir(root: str, name: str) -> bool:
    checkpoint_dir = Path(root) / name
    # by content, not by link: an overwrite interrupted after adopting a pre-commit dir leaves <name> linked to it
    return (checkpoint_dir / PRE_COMMIT_META_FILENAME).is_file() and not (
        checkpoint_dir / PARAMETRIZATION_FILENAME
    ).is_file()


def resolve_adapter(root: str, name: str, tenant: str, model_id: str) -> dict | None:
    """A committed adapter's physical dir, sglang name and parametrization; None for a dir written before commits."""
    if _is_pre_commit_dir(root, name):
        return None
    try:
        committed = resolve_adapter_dir(Path(root), name, tenant=tenant)
        if committed is None:
            return None
        parametrization = read_parametrization(committed.path)
    except AdapterOwnershipError as error:
        raise OwnershipError(f"adapter {name!r} does not belong to this tenant") from error
    # ValueError covers undecodable and unparseable files; KeyError and TypeError a parsed file of the wrong schema
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise UserInputError(f"cannot read adapter {name!r}: {error}") from error
    return {
        "path": str(committed.path),
        "lora_name": format_sglang_lora_name(model_id, name, committed.commit_id),
        "parametrization": asdict(parametrization),
    }


def resolve_full_checkpoint(root: str, name: str, tenant: str, model_id: str) -> dict | None:
    """A committed full checkpoint (``is_lora`` false); a LoRA one is refused on this gateway."""
    try:
        committed = resolve_adapter_dir(Path(root), name, tenant=tenant)
        if committed is None:
            return None
        parametrization = json.loads((committed.path / PARAMETRIZATION_FILENAME).read_text())
    except AdapterOwnershipError as error:
        raise OwnershipError(f"checkpoint {name!r} does not belong to this tenant") from error
    except (OSError, ValueError) as error:
        raise UserInputError(f"cannot read checkpoint {name!r}: {error}") from error
    if parametrization.get("is_lora", True):
        raise UserInputError(f"checkpoint {name!r} is a LoRA checkpoint; this gateway trains full models")
    return {
        "path": str(committed.path),
        "lora_name": format_sglang_lora_name(model_id, name, committed.commit_id),
        "parametrization": parametrization,
    }


def resolve_checkpoint_files(root: str, name: str, tenant: str | None) -> dict | None:
    """A committed checkpoint's physical dir, commit id and the files a client may download (not the
    gateway-private tenant.json); None when it does not exist or was written before commits. ``tenant`` None skips
    the ownership check."""
    if _is_pre_commit_dir(root, name):
        return None
    try:
        committed = resolve_adapter_dir(Path(root), name, tenant=tenant)
    except AdapterOwnershipError as error:
        raise OwnershipError(f"checkpoint {name!r} does not belong to this tenant") from error
    if committed is None:
        return None
    files = list_checkpoint_files(committed.path, private={TENANT_FILENAME})
    return {"path": str(committed.path), "commit_id": committed.commit_id, "files": files}


def delete_adapter(root: str, name: str, tenant: str | None) -> None:
    try:
        delete_adapter_dir(Path(root), name, tenant=tenant)
    except AdapterOwnershipError as error:
        raise OwnershipError(f"checkpoint {name!r} does not belong to this tenant") from error


def install_restored_checkpoint(root: str, name: str, tenant: str, commit_id: str, files_dir: str) -> None:
    """Commit a checkpoint fetched from the market's bucket under its own commit id, owned by ``tenant``; the
    files under ``files_dir`` are moved in."""
    with write_adapter_dir(Path(root), name, tenant_digest=tenant_digest(tenant), commit_id=commit_id) as written:
        for relative in list_checkpoint_files(files_dir):
            target = written.path / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(Path(files_dir) / relative, target)
    commit_adapter_dir(Path(root), name, written, overwrite=False)


# a fused HF module's adapter is recorded under its components' leaves
_FUSED_LEAF_BY_COMPONENT = {
    component: leaf for leaf, components in GDN_IN_PROJ_COMPONENTS_BY_MODULE.items() for component in components
} | {"gate_proj": "gate_up_proj", "up_proj": "gate_up_proj"}


def classify_lora_groups(target_modules, layout: HfLoraTargets) -> dict[str, bool]:
    """The train_* flags of an adapter from the HF targets it records."""
    groups = {
        "train_attn": layout.attention + layout.whole_fused_attention,
        "train_mlp": layout.mlp,
        "train_unembed": layout.unembed,
    }
    # a checkpoint records routed experts stacked (experts.down_proj) where the layout names them per expert
    groups = {
        flag: (*globs, *(g.replace(".experts.*.", ".experts.") for g in globs)) for flag, globs in groups.items()
    }
    flags = dict.fromkeys(groups, False)
    for module in target_modules:
        parent, _, leaf = module.rpartition(".")
        names = (
            (module, f"{parent}.{_FUSED_LEAF_BY_COMPONENT[leaf]}") if leaf in _FUSED_LEAF_BY_COMPONENT else (module,)
        )
        hits = [flag for flag, globs in groups.items() if any(matches_lora_target(n, g) for n in names for g in globs)]
        if not hits:
            # a checkpoint another gateway wrote may come from another model
            raise UserInputError(f"adapter target {module!r} is in no LoRA group of this model")
        flags.update(dict.fromkeys(hits, True))
    return flags


class MilesBackend:
    def __init__(
        self, trainer, router_url: str | None, lora_layout: HfLoraTargets | None = None, dp_size: int = 1, *,
        full_training: bool = False, vision: bool = False, merge_size: int = 2,
    ) -> None:
        self.trainer = trainer
        self.router_url = router_url
        self.lora_layout = lora_layout
        self.dp_size = dp_size
        self.full_training = full_training
        # Qwen3.5 image datums (--tinker-vision); merge_size is the image processor's
        self.vision = vision
        self.merge_size = merge_size
        # reliquary_gate verdicts since each slot's last optim_step: groups are judged and backed out there
        self.gate_window = GateWindow()

    def lora_groups(self, target_modules) -> dict[str, bool]:
        return classify_lora_groups(target_modules, self.lora_layout)

    async def trainer_dead(self) -> bool:
        return await self.trainer.has_errored_cell()

    async def load_slot(self, slot: int, rank: int, alpha: float, source: dict | None = None) -> dict | None:
        self.gate_window.clear(slot)
        return _slot_failure(await self.trainer.load_slot(slot, rank, alpha, source=source))

    async def unload_slot(self, slot: int) -> dict | None:
        self.gate_window.clear(slot)
        return _slot_failure(await self.trainer.unload_slot(slot))

    async def forward_backward(
        self, batch_id: int, slot_datums: list, loss_fn: str, loss_fn_config: dict
    ) -> list[dict] | dict:
        return await self._execute_batch("forward_backward", batch_id, slot_datums, loss_fn, loss_fn_config)

    async def forward_only(
        self, batch_id: int, slot_datums: list, loss_fn: str, loss_fn_config: dict
    ) -> list[dict] | dict:
        return await self._execute_batch("forward_only", batch_id, slot_datums, loss_fn, loss_fn_config)

    async def _execute_batch(
        self, method: str, batch_id: int, slot_datums: list, loss_fn: str, loss_fn_config: dict
    ) -> list[dict] | dict:
        # off the event loop: the routing decode (zlib, sort, sha256, int32 fill) is CPU work
        train_data = await asyncio.to_thread(
            _build_train_data, _pad_to_dp_multiple(slot_datums, self.dp_size), vision=self.vision,
            merge_size=self.merge_size,
        )
        if self.full_training:
            if any(slot != 0 for slot, _ in slot_datums):
                raise UserInputError("full training has one model in slot zero")
            del train_data["adapter_slots"]
        train_data["loss_fn"] = loss_fn
        train_data["loss_fn_config"] = loss_fn_config
        worker_results = await self._call_trainer(method, batch_id, train_data)
        by_index: dict[int, dict] = {}
        for worker_result in worker_results:
            if "error" in worker_result:
                return worker_result
            for datum_output in worker_result["per_datum"]:
                index = int(datum_output["sample_index"])
                if index not in by_index:
                    by_index[index] = {
                        "loss": float(datum_output["loss"]),
                        "logprobs": datum_output["logprobs"].tolist(),
                        **{key: datum_output[key].tolist() for key in EXTRA_OUTPUTS if key in datum_output},
                    }
                    if "routing_over" in datum_output:
                        # gateway-only: the service takes it out before the client's result
                        by_index[index]["routing_over"] = datum_output["routing_over"].tolist()
        outputs = [by_index[index] for index in range(len(slot_datums))]
        if loss_fn == "reliquary_gate":
            if method == "forward_backward":
                for slot in {slot for slot, _ in slot_datums}:
                    self.gate_window.record(slot, batch_id, slot_datums, outputs, loss_fn_config)
        return outputs

    async def _call_trainer(self, method: str, batch_id: int, train_data: dict) -> list:
        store = object_store.get_instance()
        data_ref = store.put(value=train_data, value_spec=ROLLOUT_DATA_VALUE_SPEC)
        try:
            return await getattr(self.trainer, method)(
                batch_id=batch_id, data_ref=data_ref
            )  # config-access-exempt: attribute selected at runtime from method
        finally:
            store.remove(data_ref)

    async def optim_step(self, adam_params_by_slot: dict[int, dict]) -> dict[int, dict]:
        """Back out every rejected reliquary_gate group first (``GateWindow``); a slot whose back-out fails is not
        stepped (its error closes the model: gradients of a rejected group must never be applied)."""
        failed, gate_metrics, plans = {}, {}, {}
        for slot in adam_params_by_slot:
            plan = plans[slot] = self.gate_window.plan(slot, _judge_groups())
            self.gate_window.clear(slot)
            for batch_id, datums, config in plan.replays:
                result = await self._execute_batch("forward_backward", batch_id, datums, "reliquary_gate", config)
                if isinstance(result, dict) and "error" in result:
                    failed[slot] = {"error": f"group back-out failed: {result['error']}"}
                    break
            gate_metrics[slot] = step_gate_metrics(plan)
        stepped = {slot: adam for slot, adam in adam_params_by_slot.items() if slot not in failed}
        results = dict(failed)
        if stepped:
            worker_results = await self.trainer.optim_step(adam_params_by_slot=stepped)
            for slot, outcome in worker_results[0].items():
                results[slot] = outcome if "error" in outcome else outcome | gate_metrics.get(slot, {})
        for slot, plan in plans.items():
            record_step_verdicts(slot, plan.rows, results[slot])
        return results

    async def save_slot(
        self, slot: int, root: str, name: str, tenant_digest: str, parametrization_fields: dict
    ) -> UncommittedAdapterDir:
        """The uncommitted state every rank agreed on; a failed save raises."""
        worker_results = await self.trainer.save_slot(
            slot=slot,
            root=root,
            name=name,
            tenant_digest=tenant_digest,
            parametrization_fields=parametrization_fields,
        )
        return worker_results[0]

    async def export_slot(
        self, slot: int, root: str, name: str, tenant_digest: str, parametrization_fields: dict
    ) -> UncommittedAdapterDir:
        """The uncommitted export every rank agreed on; a worker failure raises out of the trainer call."""
        results = await self.trainer.export_slot(
            slot=slot,
            root=root,
            name=name,
            tenant_digest=tenant_digest,
            parametrization_fields=parametrization_fields,
        )
        return results[0]

    async def export_external(
        self,
        slot: int,
        root: str,
        name: str,
        tenant_digest: str,
        parametrization_fields: dict,
        age_encryption_recipients: list[str],
    ) -> UncommittedAdapterDir:
        worker_results = await self.trainer.export_external_slot(
            slot=slot,
            root=root,
            name=name,
            tenant_digest=tenant_digest,
            parametrization_fields=parametrization_fields,
            age_encryption_recipients=age_encryption_recipients,
        )
        return worker_results[0]

    commit_adapter = staticmethod(commit_adapter)
    delete_retired_adapters = staticmethod(delete_retired_adapters)
    restore_retired_adapter = staticmethod(restore_retired_adapter)
    resolve_adapter = staticmethod(resolve_adapter)
    resolve_checkpoint_files = staticmethod(resolve_checkpoint_files)
    delete_adapter = staticmethod(delete_adapter)
    install_restored_checkpoint = staticmethod(install_restored_checkpoint)

    # -------- sampling --------

    async def sample(self, payload: dict, lora_name: str | None, lora_path: str | None = None) -> dict:
        if self.router_url is None:
            return {"error": "this gateway runs without inference engines: sample from the exported weights "
                             "(save_weights_for_sampler) with your own engine"}
        if payload.get("images"):
            raise UserInputError("image prompts sample through the miner market only (--tinker-market-url)")
        request = self._generate_request(payload, lora_name, lora_path)
        try:
            responses = await asyncio.gather(
                *[
                    post(f"{self.router_url}/generate", _with_sample_seed(request, index))
                    for index in range(payload["num_samples"])
                ],
                return_exceptions=True,
            )
            for response in responses:
                if isinstance(response, BaseException):
                    raise response
        except httpx.HTTPStatusError as error:
            if 400 <= error.response.status_code < 500 and error.response.status_code not in (408, 429):
                raise UserInputError(error.response.text) from error
            return {"error": f"{error}: {error.response.text}"}
        except httpx.HTTPError as error:
            return {"error": str(error)}
        sequences = [_to_sequence(response) for response in responses]
        for sequence in sequences:
            if "error" in sequence:
                return sequence
        result = {"sequences": sequences}
        if payload["prompt_logprobs"]:
            result["prompt_logprobs"] = _prompt_logprobs(responses[0])
        if payload["topk_prompt_logprobs"]:
            result["topk_prompt_logprobs"] = _topk_prompt_logprobs(responses[0], payload["topk_prompt_logprobs"])
        return result

    def _generate_request(self, payload: dict, lora_name: str | None, lora_path: str | None = None) -> dict:
        # every SDK SamplingParams field, which core has already validated
        params = payload["sampling_params"]
        sampling_params = {
            "max_new_tokens": params["max_tokens"],
            "temperature": params["temperature"],
            "top_p": params["top_p"],
            "top_k": params["top_k"],
        }
        if params["seed"] is not None:
            sampling_params["sampling_seed"] = params["seed"]
        stop = params["stop"]
        if stop is not None:
            if stop == []:
                # tinker defines stop=[] as disabling every stop token, EOS included
                sampling_params["ignore_eos"] = True
            elif isinstance(stop, list) and isinstance(stop[0], int):
                sampling_params["stop_token_ids"] = stop
            else:
                sampling_params["stop"] = stop
        request = {"input_ids": payload["prompt_tokens"], "sampling_params": sampling_params, "return_logprob": True}
        if payload["prompt_logprobs"] or payload["topk_prompt_logprobs"]:
            request["logprob_start_len"] = 0
        if payload["topk_prompt_logprobs"]:
            request["top_logprobs_num"] = payload["topk_prompt_logprobs"]
        if lora_name is not None:
            request["lora_path"] = lora_name
            if lora_path is not None:
                # request-carried backfill source: the engine refills an evicted version itself
                request["lora_backfill_paths"] = {lora_name: lora_path}
        return request


def _slot_failure(worker_results: list) -> dict | None:
    return next((result for result in worker_results if result is not None), None)


def _with_sample_seed(request: dict, index: int) -> dict:
    """Give each sample a distinct seed when the caller pins the request seed."""
    request = dict(request)
    params = dict(request["sampling_params"])
    if (seed := params.get("sampling_seed")) is not None:
        params["sampling_seed"] = seed + index
    request["sampling_params"] = params
    return request


def _prompt_logprobs(response: dict) -> list[float]:
    entries = response["meta_info"]["input_token_logprobs"]
    return [float("nan") if entry[0] is None else float(entry[0]) for entry in entries]


def _topk_prompt_logprobs(response: dict, k: int) -> dict:
    token_ids, logprobs = [], []
    for position in response["meta_info"]["input_top_logprobs"]:
        candidates = position or []
        candidate_token_ids = [entry[1] for entry in candidates][:k]
        candidate_logprobs = [float(entry[0]) for entry in candidates][:k]
        token_ids.append(candidate_token_ids + [0] * (k - len(candidate_token_ids)))
        logprobs.append(candidate_logprobs + [MASK_LOGPROB] * (k - len(candidate_logprobs)))
    return {"token_ids": token_ids, "logprobs": logprobs}


def _to_sequence(response: dict) -> dict:
    output_token_logprobs = response["meta_info"]["output_token_logprobs"]
    finish = response["meta_info"]["finish_reason"]["type"]
    if finish == "abort":
        # a truncated sequence must fail the request, not pass as a completed sample
        return {"error": "the engine aborted this sample; resubmit the request"}
    return {
        "tokens": [entry[1] for entry in output_token_logprobs],
        "logprobs": [entry[0] for entry in output_token_logprobs],
        "stop_reason": "length" if finish == "length" else "stop",
    }

