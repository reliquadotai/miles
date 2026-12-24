"""Full checkpoints share one inference fleet, with snapshot switches serialized."""

import asyncio
import os

from miles.tinker.runtime import MilesBackend, resolve_full_checkpoint

HF_SUBDIR = "hf"  # miles.backends.megatron_utils.full_training.actor.HF_SUBDIR (not imported: no megatron here)


class FullTrainingBackend(MilesBackend):
    def __init__(
        self,
        trainer,
        router_url: str | None,
        *,
        inference_controller,
        base_checkpoint: str,
        dp_size: int = 1,
        vision: bool = False,
        merge_size: int = 2,
    ):
        """``inference_controller`` None: a training-only gateway (no engines); sampling is refused."""
        super().__init__(
            trainer, router_url, None, dp_size, full_training=True, vision=vision, merge_size=merge_size
        )
        self.inference_controller = inference_controller
        self.base_checkpoint = base_checkpoint
        self._sampling_lock = asyncio.Lock()
        self._loaded_snapshot = None

    def lora_groups(self, target_modules) -> dict[str, bool]:
        return {"train_attn": True, "train_mlp": True, "train_unembed": True}

    resolve_adapter = staticmethod(resolve_full_checkpoint)

    async def sample(self, payload: dict, lora_name: str | None, lora_path: str | None = None) -> dict:
        if self.inference_controller is None:
            return await super().sample(payload, lora_name, lora_path)
        async with self._sampling_lock:
            # Cancellation before admission does not enqueue generation. After
            # admission, finish the calls before another sampler replaces weights.
            task = asyncio.create_task(self._sample_snapshot(payload, lora_name, lora_path))
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                try:
                    await task
                finally:
                    raise

    async def _sample_snapshot(self, payload: dict, name: str | None, path: str | None) -> dict:
        try:
            await self.pin_snapshot(name, path)
            return await super().sample(payload, None)
        except Exception as error:
            # A failed serving replica does not invalidate the training model.
            return {"error": str(error)}

    async def pin_snapshot(self, name: str | None, path: str | None) -> None:
        if self.inference_controller is None:
            return
        info = await self.inference_controller.start_update_weights()
        try:
            if not info.rollout_engines:
                raise RuntimeError("no inference engines available for full-model sampling")
            version = name or "tinker-base"
            identity = (version, info.snapshot_cell_id_to_hashes)
            if identity != self._loaded_snapshot:
                self._loaded_snapshot = None
                results = await asyncio.gather(
                    *[
                        client.update_weights_from_disk(
                            model_path=os.path.join(path, HF_SUBDIR) if path else self.base_checkpoint,
                            load_format="auto",
                            weight_version=version,
                        )
                        for client in info.rollout_engines
                    ],
                    return_exceptions=True,
                )
                for result in results:
                    if isinstance(result, BaseException):
                        raise result
                    if isinstance(result, dict) and result.get("success") is False:
                        raise RuntimeError(f"inference weight load failed: {result}")
                versions = await asyncio.gather(*[client.get_weight_version() for client in info.rollout_engines])
                if not all(str(actual) == version for actual in versions):
                    raise RuntimeError(f"inference replicas did not load snapshot {version!r}: {versions}")
                self._loaded_snapshot = identity
        except BaseException:
            self._loaded_snapshot = None
            await self.inference_controller.abort_update_weights()
            raise
        # main's protocol: the lock is released by end_update_weights, which names the cells that failed
        await self.inference_controller.end_update_weights(
            snapshot_cell_id_to_hashes=info.snapshot_cell_id_to_hashes, failed_cell_ids=[]
        )
