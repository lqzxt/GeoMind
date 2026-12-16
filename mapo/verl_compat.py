from __future__ import annotations

from typing import Any

import torch

from .core import MAPOConfig, MapoIntegrationError


def install_mapo_actor_update(actor: Any) -> None:
    from types import MethodType

    actor.update_policy = MethodType(mapo_update_policy, actor)


def mapo_update_policy(actor: Any, data: Any) -> dict[str, list[float]]:
    from verl.utils.device import get_device_id
    from verl.utils.py_functional import append_to_dict

    if actor.config.get("use_dynamic_bsz", False):
        raise MapoIntegrationError("MAPO currently requires use_dynamic_bsz=False")
    actor.actor_module.train()

    config_values = data.meta_info.get("mapo_config", {})
    mapo_config = MAPOConfig(
        group_size=int(config_values.get("group_size", 8)),
        epsilon=float(config_values.get("epsilon", 1e-6)),
        gamma=float(config_values.get("gamma", 0.6)),
        kl_coefficient=float(config_values.get("kl_coefficient", 0.04)),
        learning_rate=float(config_values.get("learning_rate", 5e-6)),
        clip_ratio_low=float(config_values.get("clip_ratio_low", 0.2)),
        clip_ratio_high=float(config_values.get("clip_ratio_high", 0.2)),
        loss_agg_mode=str(config_values.get("loss_agg_mode", "module-token-mean")),
        modules=tuple(config_values.get("modules", MAPOConfig().modules)),
    )
    batch_keys = [
        "responses",
        "response_mask",
        "input_ids",
        "attention_mask",
        "position_ids",
        "old_log_probs",
        "ref_log_prob",
        "mapo_advantages",
        "mapo_gate",
        "mapo_module_index",
    ]
    non_tensor_keys = ["multi_modal_inputs"] if "multi_modal_inputs" in data.non_tensor_batch else []
    selected = data.select(batch_keys=batch_keys, non_tensor_batch_keys=non_tensor_keys)
    mini_batches = selected.split(actor.config.ppo_mini_batch_size)
    on_policy = len(mini_batches) == 1 and actor.config.ppo_epochs == 1
    metrics: dict[str, list[float]] = {}

    for _ in range(actor.config.ppo_epochs):
        for mini_batch in mini_batches:
            module_indices = mini_batch.batch["mapo_module_index"]
            response_mask = mini_batch.batch["response_mask"]
            module_token_counts = torch.stack(
                [response_mask[module_indices == index].sum() for index in range(len(mapo_config.modules))]
            ).to(get_device_id())
            world_size = 1
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(module_token_counts)
                world_size = torch.distributed.get_world_size()
            micro_batches = mini_batch.split(actor.config.ppo_micro_batch_size_per_gpu)
            actor.actor_optimizer.zero_grad()

            for micro_batch in micro_batches:
                micro_batch = micro_batch.to(get_device_id())
                model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
                response_mask = model_inputs["response_mask"]
                entropy, log_prob = actor._forward_micro_batch(
                    model_inputs,
                    temperature=data.meta_info["temperature"],
                    calculate_entropy=actor.config.entropy_coeff != 0,
                )
                loss_data = dict(model_inputs)
                if on_policy:
                    loss_data["old_log_probs"] = log_prob.detach()
                from .adapter import _mapo_policy_loss

                policy_loss, loss_metrics = _mapo_policy_loss(
                    config=actor.config,
                    model_output={"log_probs": log_prob},
                    data=loss_data,
                    mapo_config=mapo_config,
                    module_token_counts=module_token_counts,
                )
                if actor.config.entropy_coeff != 0:
                    from verl.trainer.ppo.core_algos import agg_loss

                    entropy_loss = agg_loss(
                        loss_mat=entropy,
                        loss_mask=response_mask,
                        loss_agg_mode=actor.config.loss_agg_mode,
                    )
                    policy_loss = policy_loss - entropy_loss * actor.config.entropy_coeff

                loss_scale = float(world_size)
                loss = policy_loss * loss_scale
                if actor.scaler is not None:
                    actor.scaler.scale(loss).backward()
                else:
                    loss.backward()
                append_to_dict(
                    metrics,
                    {
                        "actor/pg_loss": policy_loss.detach().item() * loss_scale,
                        "mapo/loss": loss_metrics["mapo_loss"],
                    },
                )

            grad_norm = actor._optimizer_step()
            append_to_dict(metrics, {"actor/grad_norm": grad_norm.detach().item()})

    actor.actor_optimizer.zero_grad()
    return metrics


def validate_verl_installation() -> None:
    try:
        from importlib.metadata import version as package_version
        from packaging.version import Version

        import verl
        from verl import DataProto
        from verl.workers.actor.dp_actor import DataParallelPPOActor
        from verl.workers.fsdp_workers import ActorRolloutRefWorker, AsyncActorRolloutRefWorker
        from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
        from verl.trainer.ppo.utils import Role
    except ImportError as exc:
        raise MapoIntegrationError("Install the supported AgentLightning, VERL, and vLLM dependencies") from exc

    version = str(getattr(verl, "__version__", ""))
    if Version(version or "0").base_version != "0.7.0" or Version(version or "0").is_prerelease:
        raise MapoIntegrationError(
            f"MAPO training supports VERL 0.7.0 with AgentLightning 0.3.0, found VERL {version or 'unknown'}"
        )
    try:
        agentlightning_version = package_version("agentlightning")
        vllm_version = package_version("vllm")
    except Exception as exc:
        raise MapoIntegrationError("MAPO requires AgentLightning 0.3.0 and vLLM 0.10.0") from exc
    agentlightning_release = Version(agentlightning_version)
    vllm_release = Version(vllm_version)
    if (
        agentlightning_release.base_version != "0.3.0"
        or agentlightning_release.is_prerelease
        or vllm_release.base_version != "0.10.0"
        or vllm_release.is_prerelease
    ):
        raise MapoIntegrationError(
            "MAPO training supports AgentLightning 0.3.0, VERL 0.7.0, and vLLM 0.10.0, "
            f"found AgentLightning {agentlightning_version} and vLLM {vllm_version}"
        )
    if not callable(getattr(DataParallelPPOActor, "update_policy", None)):
        raise MapoIntegrationError("VERL DataParallelPPOActor.update_policy is unavailable")
    for method in ("init_model", "compute_ref_log_prob", "compute_log_prob"):
        if not callable(getattr(ActorRolloutRefWorker, method, None)):
            raise MapoIntegrationError(f"VERL FSDP actor worker.{method} is unavailable")
    if not callable(getattr(AsyncActorRolloutRefWorker, "init_model", None)):
        raise MapoIntegrationError("VERL asynchronous FSDP worker is unavailable")
    for method in ("update_actor", "compute_ref_log_prob"):
        if not callable(getattr(AsyncActorRolloutRefWorker, method, None)):
            raise MapoIntegrationError(f"VERL asynchronous FSDP worker.{method} is unavailable")
    for method in ("_forward_micro_batch", "_optimizer_step"):
        if not callable(getattr(DataParallelPPOActor, method, None)):
            raise MapoIntegrationError(f"VERL DataParallelPPOActor.{method} is unavailable")
    for method in ("select", "split", "to"):
        if not callable(getattr(DataProto, method, None)):
            raise MapoIntegrationError(f"VERL DataProto.{method} is unavailable")
    if not all(hasattr(Role, name) for name in ("ActorRollout", "RefPolicy")):
        raise MapoIntegrationError("VERL ActorRollout and RefPolicy worker roles are unavailable")
    if (
        not callable(register)
        or not callable(make_nd_compute_dataproto_dispatch_fn)
        or not hasattr(Dispatch, "ONE_TO_ALL")
    ):
        raise MapoIntegrationError("VERL worker dispatch API is incompatible")
