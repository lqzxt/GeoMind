from __future__ import annotations

from typing import Any

import torch

from .core import MapoIntegrationError, masked_mean_prompt_embeddings
from .verl_compat import install_mapo_actor_update


class ReferenceEmbeddingError(RuntimeError):
    pass


def extract_prompt_mask(attention_mask: torch.Tensor, response_mask: torch.Tensor) -> torch.Tensor:
    if attention_mask.ndim != 2 or response_mask.ndim != 2:
        raise ValueError("attention_mask and response_mask must be two-dimensional")
    if attention_mask.shape[0] != response_mask.shape[0]:
        raise ValueError("attention_mask and response_mask must have the same batch size")
    prompt_mask = attention_mask.bool().clone()
    if response_mask.shape == attention_mask.shape:
        prompt_mask &= ~response_mask.bool()
        return prompt_mask
    if response_mask.shape[1] > attention_mask.shape[1]:
        raise ValueError("response_mask cannot be longer than attention_mask")
    prompt_mask[:, -response_mask.shape[1] :] &= ~response_mask.bool()
    return prompt_mask


def masked_reference_embedding(hidden_states: torch.Tensor, prompt_mask: torch.Tensor) -> torch.Tensor:
    return masked_mean_prompt_embeddings(hidden_states, prompt_mask)


def _reference_module(worker: Any) -> Any:
    candidates = [
        getattr(getattr(worker, "ref_policy", None), "actor_module", None),
        getattr(worker, "ref_module_fsdp", None),
        getattr(worker, "ref_module", None),
        getattr(getattr(worker, "ref", None), "engine", None),
    ]
    for candidate in candidates:
        if candidate is not None and hasattr(candidate, "named_modules"):
            return candidate
    raise ReferenceEmbeddingError("Unable to locate the frozen reference model module")


def _last_transformer_layer(module: Any) -> Any:
    candidates = []
    for name, child in module.named_modules():
        parts = name.split(".")
        if len(parts) >= 2 and parts[-2] in {"layers", "h", "blocks"} and parts[-1].isdigit():
            candidates.append((name, child))
    if not candidates:
        raise ReferenceEmbeddingError("Unable to locate the final Transformer layer")
    return candidates[-1][1]


def _hidden_tensor(output: Any) -> torch.Tensor | None:
    if isinstance(output, torch.Tensor) and output.ndim >= 2:
        return output
    if isinstance(output, (tuple, list)):
        for value in output:
            tensor = _hidden_tensor(value)
            if tensor is not None:
                return tensor
    if isinstance(output, dict):
        for value in output.values():
            tensor = _hidden_tensor(value)
            if tensor is not None:
                return tensor
    return None


def _batch_value(data: Any, name: str) -> torch.Tensor:
    value = data.batch.get(name)
    if value is None:
        raise ReferenceEmbeddingError(f"Reference batch is missing {name}")
    return value


def _attach_embeddings(output: Any, embeddings: torch.Tensor) -> Any:
    if output is None or not hasattr(output, "batch"):
        raise ReferenceEmbeddingError("Reference worker did not return a data batch")
    output.batch["mapo_state_embedding"] = embeddings.detach().cpu()
    return output


def _reference_dispatch(method):
    try:
        from verl.single_controller.base.decorator import register
        try:
            from verl.single_controller.base.decorator import make_nd_compute_dataproto_dispatch_fn

            dispatch_mode = make_nd_compute_dataproto_dispatch_fn(mesh_name="actor")
        except ImportError:
            from verl.single_controller.base.decorator import Dispatch

            dispatch_mode = Dispatch.DP_COMPUTE_PROTO
        return register(dispatch_mode=dispatch_mode)(method)
    except ImportError:
        return method


def _worker_init_dispatch(method):
    try:
        from verl.single_controller.base.decorator import Dispatch, register

        return register(dispatch_mode=Dispatch.ONE_TO_ALL)(method)
    except ImportError:
        return method


class MapoActorWorkerMixin:
    @_worker_init_dispatch
    def init_model(self):
        result = super().init_model()
        actor = getattr(self, "actor", None)
        if actor is None:
            raise MapoIntegrationError("VERL actor worker did not initialize a policy actor")
        install_mapo_actor_update(actor)
        return result


class MapoReferenceEmbeddingMixin:
    @_reference_dispatch
    def compute_ref_log_prob(self, data: Any) -> Any:
        module = _reference_module(self)
        layer = _last_transformer_layer(module)
        captured: list[torch.Tensor] = []

        def capture(_module: Any, _inputs: Any, output: Any) -> None:
            tensor = _hidden_tensor(output)
            if tensor is not None:
                captured.append(tensor.detach())

        handle = layer.register_forward_hook(capture)
        try:
            output = super().compute_ref_log_prob(data)
        finally:
            handle.remove()

        if not captured:
            raise ReferenceEmbeddingError("Reference forward did not expose hidden states")
        hidden_states = captured[0] if len(captured) == 1 else torch.cat(captured, dim=0)
        attention_mask = _batch_value(data, "attention_mask")
        response_mask = data.batch.get("response_mask")
        if response_mask is None:
            responses = _batch_value(data, "responses")
            response_mask = torch.ones_like(responses)
        prompt_mask = extract_prompt_mask(attention_mask, response_mask)
        embeddings = masked_reference_embedding(hidden_states, prompt_mask)
        return _attach_embeddings(output, embeddings)


try:
    from verl.workers.fsdp_workers import ActorRolloutRefWorker as FSDPActorRolloutRefWorker
except ImportError:
    FSDPActorRolloutRefWorker = object

try:
    from verl.workers.fsdp_workers import AsyncActorRolloutRefWorker as AsyncFSDPActorRolloutRefWorker
except ImportError:
    AsyncFSDPActorRolloutRefWorker = object

try:
    from verl.workers.megatron_workers import ActorRolloutRefWorker as MegatronActorRolloutRefWorker
except ImportError:
    MegatronActorRolloutRefWorker = object


class MapoFSDPActorRolloutRefWorker(MapoReferenceEmbeddingMixin, FSDPActorRolloutRefWorker):
    pass


class MapoAsyncFSDPActorRolloutRefWorker(
    MapoActorWorkerMixin,
    MapoReferenceEmbeddingMixin,
    AsyncFSDPActorRolloutRefWorker,
):
    pass


class MapoMegatronActorRolloutRefWorker(MapoReferenceEmbeddingMixin, MegatronActorRolloutRefWorker):
    pass
