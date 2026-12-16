from __future__ import annotations

import inspect
from functools import partial
from typing import Any, Dict, Mapping, Sequence

import numpy as np
import torch

from .core import (
    MAPOConfig,
    compute_mapo_loss,
    compute_module_advantages,
    compute_state_dispersion,
    compute_state_gate,
    MapoIntegrationError,
)
from .reference_worker import (
    MapoAsyncFSDPActorRolloutRefWorker,
    MapoFSDPActorRolloutRefWorker,
)


try:
    from agentlightning.adapter.triplet import TracerTraceToTriplet, TraceTree
    from agentlightning.types import Span
except ImportError:
    TracerTraceToTriplet = object
    TraceTree = None
    Span = None

try:
    from agentlightning.algorithm.verl import VERL
    from agentlightning.verl.daemon import AgentModeDaemon
    from agentlightning.verl.trainer import AgentLightningTrainer
except ImportError:
    VERL = None
    AgentModeDaemon = object
    AgentLightningTrainer = object


class MapoTraceAdapter(TracerTraceToTriplet):
    @staticmethod
    def reward_metadata(attributes: Mapping[str, Any]) -> Dict[str, Any]:
        module = attributes.get("mapo.module")
        if module is None:
            raise MapoIntegrationError("MAPO reward is missing mapo.module metadata")
        if module not in MAPOConfig().modules:
            raise MapoIntegrationError(f"Unknown MAPO module: {module}")
        return {"mapo_module": module}

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if TraceTree is None:
            raise MapoIntegrationError("AgentLightning 0.3+ is required for MapoTraceAdapter")
        super().__init__(*args, **kwargs)

    def _match_mapo_rewards(self, tree: Any, llm_calls: Sequence[Any]) -> Dict[str, Any]:
        ordered = sorted(llm_calls, key=lambda call: call.start_time)
        overlapping = any(
            left.end_time > right.start_time or left.start_time == right.start_time
            for left, right in zip(ordered, ordered[1:])
        )
        by_response = {}
        for call in ordered:
            attrs = call.span.attributes or {}
            response_id = attrs.get("gen_ai.response.id") or attrs.get("agentlightning.operation.output.id")
            if response_id:
                if response_id in by_response:
                    raise MapoIntegrationError(f"Ambiguous LLM response ID: {response_id}")
                by_response[response_id] = call

        matches = {}
        for item in tree.traverse():
            if not item.is_reward_span():
                continue
            attrs = item.span.attributes or {}
            if not any(key.startswith("mapo.") for key in attrs):
                continue
            metadata = self.reward_metadata(attrs)
            module = metadata["mapo_module"]
            value = item.maybe_reward_dict().get("value")
            if value is None:
                raise MapoIntegrationError(f"Missing reward value for {module}")
            response_id = attrs.get("mapo.response_id")
            index = attrs.get("mapo.call_index")
            if response_id is not None:
                call = by_response.get(response_id)
                if call is None:
                    raise MapoIntegrationError(f"Unknown LLM response ID: {response_id}")
                if index is not None and not overlapping and (
                    type(index) is not int or not 0 <= index < len(ordered) or ordered[index] is not call
                ):
                    raise MapoIntegrationError(f"Conflicting MAPO call links for {response_id}")
            elif type(index) is int and 0 <= index < len(ordered):
                if overlapping:
                    raise MapoIntegrationError("Overlapping LLM calls require response IDs")
                call = ordered[index]
            else:
                raise MapoIntegrationError(f"Missing or invalid MAPO call link for {module}")
            if call.end_time > item.start_time:
                raise MapoIntegrationError(f"Reward precedes completion of LLM call {call.id}")
            match = matches.setdefault(call.id, {"reward": 0.0, **metadata})
            if match["mapo_module"] != module or (call.span.attributes or {}).get("mapo.module", module) != module:
                raise MapoIntegrationError(f"Conflicting MAPO modules matched to LLM call {call.id}")
            match["reward"] += float(value)
        return matches

    def adapt(self, source: Sequence[Any], /) -> list[Any]:
        normalized = [
            Span.from_opentelemetry(span, "dummy", "dummy", 0) if hasattr(span, "get_span_context") else span
            for span in source
        ]
        tree = TraceTree.from_spans(normalized)
        if getattr(self, "repair_hierarchy", False):
            tree.repair_hierarchy()
        llm_calls = tree.find_llm_calls(
            llm_call_match=getattr(self, "llm_call_match", r"openai\.chat\.completion"),
            agent_match=getattr(self, "agent_match", None),
            within_matching_subtree="*" if getattr(self, "agent_match", None) is None else None,
            within_reward=False if getattr(self, "exclude_llm_call_in_reward", True) else None,
            within_llm_call=False if getattr(self, "_skip_empty_token_spans", False) else None,
            existing_llm_call_response_ids=set(),
        )
        filtered_calls = []
        transitions = []
        for call, agent_name in sorted(llm_calls, key=lambda pair: pair[0].start_time):
            triplet = tree.span_to_triplet(call.span, agent_name)
            if getattr(self, "_skip_empty_token_spans", False) and (
                not triplet.prompt.get("token_ids") or not triplet.response.get("token_ids")
            ):
                continue
            filtered_calls.append(call)
            transitions.append((call.id, triplet))
        matched_rewards = self._match_mapo_rewards(tree, filtered_calls)
        result = []
        for call_id, triplet in transitions:
            match = matched_rewards.get(call_id)
            if match is None:
                raise MapoIntegrationError(f"No MAPO reward matched to LLM call {call_id}")
            metadata = dict(triplet.metadata or {})
            metadata["mapo_module"] = match["mapo_module"]
            metadata.pop("mapo_state_embedding", None)
            result.append(triplet.model_copy(update={"reward": match["reward"], "metadata": metadata}))
        return result


class _MapoDaemonMethods:
    @staticmethod
    def attach_mapo_fields(
        batch: Any,
        modules: Sequence[str],
        state_embeddings: Sequence[Sequence[float] | None] | None = None,
        rewards: Sequence[float] | None = None,
    ) -> Any:
        batch.non_tensor_batch["mapo_module"] = np.asarray(modules, dtype=object)
        if state_embeddings is not None:
            if len(modules) != len(state_embeddings):
                raise MapoIntegrationError("MAPO module and reference-state fields must have equal lengths")
            if any(embedding is None for embedding in state_embeddings):
                raise MapoIntegrationError("MAPO reference-state embeddings must be complete when provided")
            batch.non_tensor_batch["mapo_state_embedding"] = np.asarray(state_embeddings, dtype=np.float32)
        if rewards is not None:
            if len(rewards) != len(modules):
                raise MapoIntegrationError("MAPO rewards must match transition metadata")
            batch.non_tensor_batch["mapo_reward"] = np.asarray(rewards, dtype=np.float32)
        return batch

    def get_train_data_batch(self, *args: Any, **kwargs: Any) -> tuple[Any, Any]:
        batch, metrics = super().get_train_data_batch(*args, **kwargs)
        rollout_ids = batch.non_tensor_batch.get("rollout_id_list")
        turn_indices = batch.non_tensor_batch.get("turn_index_list")
        if rollout_ids is None or turn_indices is None:
            raise MapoIntegrationError("MAPO requires transition-level rollout and turn metadata")
        if len(rollout_ids) != len(turn_indices):
            raise MapoIntegrationError("Rollout IDs and turn indices must have equal lengths")
        modules = []
        embeddings = []
        rewards = []
        for rollout_id, turn_index in zip(rollout_ids, turn_indices):
            rollout = self._completed_rollouts_v0.get(str(rollout_id))
            if rollout is None or not 0 <= int(turn_index) < len(rollout.triplets):
                raise MapoIntegrationError(f"Unknown MAPO transition: {rollout_id}/{turn_index}")
            triplet = rollout.triplets[int(turn_index)]
            metadata = triplet.metadata or {}
            modules.append(metadata.get("mapo_module"))
            embeddings.append(metadata.get("mapo_state_embedding"))
            rewards.append(triplet.reward)
        if any(module is None for module in modules):
            raise MapoIntegrationError("MAPO module metadata is required for every transition")
        if any(reward is None for reward in rewards):
            raise MapoIntegrationError("MAPO reward values are required for every transition")
        state_embeddings = embeddings if all(embedding is not None for embedding in embeddings) else None
        return self.attach_mapo_fields(batch, modules, state_embeddings, rewards), metrics


if AgentModeDaemon is object:

    class MapoDaemon(_MapoDaemonMethods):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise MapoIntegrationError("AgentLightning 0.3+ is required for MapoDaemon")

else:

    class MapoDaemon(_MapoDaemonMethods, AgentModeDaemon):
        pass


class _MapoTrainerMethods:
    @staticmethod
    def merge_reference_embeddings(batch: Any, output: Any) -> Any:
        output_batch = getattr(output, "batch", None)
        if output_batch is None:
            raise MapoIntegrationError("MAPO reference worker did not return a data batch")
        embeddings = output_batch.get("mapo_state_embedding")
        if embeddings is None:
            raise MapoIntegrationError("MAPO reference worker did not return state embeddings")
        target_batch = getattr(batch, "batch", None)
        if target_batch is None:
            raise MapoIntegrationError("MAPO training batch does not expose tensor fields")
        response_mask = target_batch.get("response_mask")
        if response_mask is not None and embeddings.shape[0] != response_mask.shape[0]:
            raise MapoIntegrationError("MAPO reference embeddings must match the transition count")
        target_batch["mapo_state_embedding"] = embeddings
        return output

    @staticmethod
    def require_state_embeddings(batch: Mapping[str, Any]) -> Any:
        if hasattr(batch, "batch"):
            embeddings = batch.batch.get("mapo_state_embedding")
        else:
            embeddings = batch.get("mapo_state_embedding")
        if embeddings is None or any(embedding is None for embedding in embeddings):
            raise MapoIntegrationError("MAPO reference-state embeddings are required for every transition")
        return embeddings


if AgentLightningTrainer is object:

    class MapoTrainer(_MapoTrainerMethods):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise MapoIntegrationError("AgentLightning 0.3+ is required for MapoTrainer")

else:

    class MapoTrainer(_MapoTrainerMethods, AgentLightningTrainer):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _install_reference_workers(kwargs)
            super().__init__(*args, **kwargs)

        def _reference_log_prob(self, batch: Any) -> Any:
            if getattr(self, "ref_in_actor", False):
                worker = getattr(self, "actor_rollout_wg", None)
            else:
                worker = getattr(self, "ref_policy_wg", None)
            if worker is None:
                raise MapoIntegrationError("MAPO reference policy worker is unavailable")
            self._mapo_state_embedding = None
            output = worker.compute_ref_log_prob(batch)
            output = self.merge_reference_embeddings(batch, output)
            self._mapo_state_embedding = output.batch["mapo_state_embedding"]
            return output

        def _compute_reference_log_prob(self, batch: Any) -> Any:
            return self._reference_log_prob(batch)

        def _compute_ref_log_prob(self, batch: Any) -> Any:
            return self._reference_log_prob(batch)

        def _compute_mapo_advantage(self, batch: Any, **kwargs: Any) -> Any:
            mapo_config = MAPOConfig(
                group_size=int(self.config.mapo.group_size),
                epsilon=float(self.config.mapo.epsilon),
                gamma=float(self.config.mapo.gamma),
                kl_coefficient=float(self.config.mapo.kl_coefficient),
                learning_rate=float(self.config.mapo.learning_rate),
                clip_ratio_low=float(self.config.mapo.clip_ratio_low),
                clip_ratio_high=float(self.config.mapo.clip_ratio_high),
                loss_agg_mode=str(self.config.mapo.loss_agg_mode),
            )
            modules = [str(value) for value in batch.non_tensor_batch["mapo_module"]]
            group_ids = [str(value) for value in batch.non_tensor_batch["data_id_list"]]
            device = batch.batch["response_mask"].device
            rewards = torch.as_tensor(batch.non_tensor_batch["mapo_reward"], dtype=torch.float32, device=device)
            embedding_values = batch.batch.get("mapo_state_embedding")
            if embedding_values is None:
                embedding_values = batch.non_tensor_batch.get("mapo_state_embedding")
            if embedding_values is None:
                embedding_values = getattr(self, "_mapo_state_embedding", None)
            if embedding_values is None:
                raise MapoIntegrationError("MAPO reference-state embeddings were not returned by the reference worker")
            embeddings = torch.as_tensor(embedding_values, dtype=torch.float32, device=device)
            advantages = compute_module_advantages(rewards, modules, group_ids, mapo_config)
            dispersion = compute_state_dispersion(embeddings, modules, group_ids)
            gates = compute_state_gate(dispersion, mapo_config)
            response_mask = batch.batch["response_mask"]
            module_indices = torch.tensor(
                [mapo_config.modules.index(module) for module in modules],
                dtype=torch.long,
                device=device,
            )
            batch.batch["mapo_advantages"] = advantages
            batch.batch["mapo_gate"] = gates
            batch.batch["mapo_module_index"] = module_indices
            batch.batch["advantages"] = advantages.unsqueeze(-1) * response_mask
            batch.batch["returns"] = batch.batch["advantages"]
            batch.meta_info["mapo_config"] = {
                "group_size": mapo_config.group_size,
                "epsilon": mapo_config.epsilon,
                "gamma": mapo_config.gamma,
                "kl_coefficient": mapo_config.kl_coefficient,
                "learning_rate": mapo_config.learning_rate,
                "clip_ratio_low": mapo_config.clip_ratio_low,
                "clip_ratio_high": mapo_config.clip_ratio_high,
                "loss_agg_mode": mapo_config.loss_agg_mode,
                "modules": list(mapo_config.modules),
            }
            return batch

        def _train_step(self, batch_dict: dict) -> dict:
            actor_worker = getattr(self, "actor_rollout_wg", None)
            if actor_worker is None:
                raise MapoIntegrationError("MAPO actor rollout worker is unavailable")
            import agentlightning.verl.trainer as trainer_module

            original_compute_advantage = trainer_module.compute_advantage
            trainer_module.compute_advantage = lambda batch, **kwargs: self._compute_mapo_advantage(batch, **kwargs)
            try:
                return super()._train_step(batch_dict)
            finally:
                trainer_module.compute_advantage = original_compute_advantage


def build_mapo_algorithm(config: Dict[str, Any]) -> Any:
    if VERL is None:
        raise MapoIntegrationError("AgentLightning 0.3.0 with VERL 0.7.0 is required for MAPO training")
    from .verl_compat import validate_verl_installation

    validate_verl_installation()
    signature = inspect.signature(VERL)
    if "trainer_cls" not in signature.parameters or "daemon_cls" not in signature.parameters:
        raise MapoIntegrationError("Installed AgentLightning VERL does not support custom MAPO Trainer injection")
    return VERL(config, trainer_cls=MapoTrainer, daemon_cls=MapoDaemon)


def _install_reference_workers(kwargs: Dict[str, Any]) -> None:
    mapping = kwargs.get("role_worker_mapping")
    config = kwargs.get("config")
    if mapping is None or config is None:
        return
    strategy = _read_config_value(config, ("actor_rollout_ref", "actor", "strategy"))
    if strategy is None:
        raise MapoIntegrationError("MAPO reference worker injection requires actor strategy configuration")
    strategy = str(strategy)
    if strategy not in {"fsdp", "fsdp2"}:
        raise MapoIntegrationError(f"MAPO reference embeddings do not support strategy {strategy}")
    rollout_mode = _read_config_value(config, ("actor_rollout_ref", "rollout", "mode"))
    if rollout_mode != "async":
        raise MapoIntegrationError("AgentLightning with VERL requires actor_rollout_ref.rollout.mode=async")
    use_kl_loss = _read_config_value(config, ("actor_rollout_ref", "actor", "use_kl_loss"))
    kl_loss_coef = _read_config_value(config, ("actor_rollout_ref", "actor", "kl_loss_coef"))
    if use_kl_loss is not True or float(kl_loss_coef or 0.0) != 0.0:
        raise MapoIntegrationError("MAPO requires use_kl_loss=true and kl_loss_coef=0 for its custom reference KL loss")
    try:
        import ray
    except ImportError as exc:
        raise MapoIntegrationError("Ray is required for MAPO reference worker injection") from exc
    actor_role_found = False
    reference_role_found = False
    for role in list(mapping):
        role_name = str(getattr(role, "name", role)).replace("_", "").lower()
        if role_name == "actorrollout":
            mapping[role] = ray.remote(MapoAsyncFSDPActorRolloutRefWorker)
            actor_role_found = True
        elif role_name in {"refpolicy", "actorrolloutref"}:
            mapping[role] = ray.remote(MapoFSDPActorRolloutRefWorker)
            reference_role_found = True
    if not actor_role_found or not reference_role_found:
        raise MapoIntegrationError("VERL worker mapping must include ActorRollout and RefPolicy roles")


def _read_config_value(config: Any, path: Sequence[str]) -> Any:
    current = config
    for key in path:
        if isinstance(current, Mapping):
            current = current.get(key)
        else:
            current = getattr(current, key, None)
        if current is None:
            return None
    return current


def build_mapo_policy_loss(mapo_config: MAPOConfig):
    return partial(_mapo_policy_loss, mapo_config=mapo_config)


def _mapo_policy_loss(
    config: Any,
    model_output: Mapping[str, Any],
    data: Mapping[str, Any],
    dp_group: Any = None,
    mapo_config: MAPOConfig | None = None,
    module_token_counts: torch.Tensor | None = None,
):
    if mapo_config is None:
        raise MapoIntegrationError("MAPO policy loss requires MAPO configuration")
    required_fields = (
        "response_mask",
        "old_log_probs",
        "ref_log_prob",
        "mapo_advantages",
        "mapo_gate",
        "mapo_module_index",
    )
    missing = [field for field in required_fields if data.get(field) is None]
    if missing:
        raise MapoIntegrationError(f"MAPO policy loss is missing fields: {missing}")
    current_log_probs = _to_padded_tensor(model_output.get("log_probs"))
    old_log_probs = _to_padded_tensor(data["old_log_probs"])
    reference_log_probs = _to_padded_tensor(data["ref_log_prob"])
    response_mask = _to_padded_tensor(data["response_mask"])
    advantages = torch.as_tensor(data["mapo_advantages"], dtype=current_log_probs.dtype, device=current_log_probs.device)
    gates = torch.as_tensor(data["mapo_gate"], dtype=current_log_probs.dtype, device=current_log_probs.device)
    module_indices = torch.as_tensor(data["mapo_module_index"], dtype=torch.long, device=current_log_probs.device)
    if module_indices.ndim != 1:
        raise MapoIntegrationError("MAPO module indices must be one-dimensional")
    if any(index < 0 or index >= len(mapo_config.modules) for index in module_indices.tolist()):
        raise MapoIntegrationError("MAPO module indices contain an unknown module")
    module_names = [mapo_config.modules[index] for index in module_indices.tolist()]
    loss = compute_mapo_loss(
        current_log_probs=current_log_probs,
        old_log_probs=old_log_probs,
        reference_log_probs=reference_log_probs,
        response_mask=response_mask,
        advantages=advantages,
        gates=gates,
        module_names=module_names,
        config=mapo_config,
        module_token_counts=module_token_counts,
    )
    return loss, {"mapo_loss": loss.detach().item()}


def _to_padded_tensor(value: Any) -> torch.Tensor:
    if value is None:
        raise MapoIntegrationError("MAPO policy loss received an empty tensor")
    if getattr(value, "is_nested", False):
        return value.to_padded_tensor(0.0)
    if not isinstance(value, torch.Tensor):
        return torch.as_tensor(value)
    return value
