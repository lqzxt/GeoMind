from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import torch


DEFAULT_MODULES: Tuple[str, ...] = ("planner", "trend", "reasoning", "reflector")


class MapoIntegrationError(RuntimeError):
    pass


@dataclass(frozen=True)
class MAPOConfig:
    group_size: int = 8
    epsilon: float = 1e-6
    gamma: float = 0.6
    kl_coefficient: float = 0.04
    learning_rate: float = 5e-6
    clip_ratio_low: float = 0.2
    clip_ratio_high: float = 0.2
    loss_agg_mode: str = "module-token-mean"
    modules: Tuple[str, ...] = DEFAULT_MODULES

    def __post_init__(self) -> None:
        if self.group_size < 2:
            raise ValueError("group_size must be at least 2")
        if self.epsilon <= 0:
            raise ValueError("epsilon must be positive")
        if self.gamma < 0:
            raise ValueError("gamma must be non-negative")
        if self.kl_coefficient < 0:
            raise ValueError("kl_coefficient must be non-negative")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.clip_ratio_low < 0 or self.clip_ratio_high < 0:
            raise ValueError("clip ratios must be non-negative")
        if self.loss_agg_mode != "module-token-mean":
            raise ValueError("MAPO requires module-token-mean loss aggregation")
        if tuple(self.modules) != DEFAULT_MODULES:
            raise ValueError("MAPO requires planner, trend, reasoning, and reflector modules")


def _validate_transition_metadata(
    values: torch.Tensor,
    module_names: Sequence[str],
    group_ids: Sequence[str],
) -> None:
    if values.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if len(module_names) != values.shape[0] or len(group_ids) != values.shape[0]:
        raise ValueError("transition metadata must match the first tensor dimension")


def compute_module_advantages(
    rewards: torch.Tensor,
    module_names: Sequence[str],
    group_ids: Sequence[str],
    config: MAPOConfig,
) -> torch.Tensor:
    _validate_transition_metadata(rewards, module_names, group_ids)
    advantages = torch.zeros_like(rewards)

    for group_id in dict.fromkeys(group_ids):
        for module in config.modules:
            indices = [
                index
                for index, (candidate_group, candidate_module) in enumerate(zip(group_ids, module_names))
                if candidate_group == group_id and candidate_module == module
            ]
            if not indices:
                continue
            values = rewards[indices]
            centered = values - values.mean()
            scale = values.std(unbiased=False)
            advantages[indices] = centered / (scale + config.epsilon)

    unknown_modules = set(module_names).difference(config.modules)
    if unknown_modules:
        raise ValueError(f"unknown MAPO modules: {sorted(unknown_modules)}")
    return advantages


def compute_state_dispersion(
    embeddings: torch.Tensor,
    module_names: Sequence[str],
    group_ids: Sequence[str],
) -> torch.Tensor:
    if embeddings.ndim != 2:
        raise ValueError("embeddings must be two-dimensional")
    if len(module_names) != embeddings.shape[0] or len(group_ids) != embeddings.shape[0]:
        raise ValueError("transition metadata must match the first tensor dimension")

    dispersion = torch.zeros(embeddings.shape[0], dtype=embeddings.dtype, device=embeddings.device)

    for group_id in dict.fromkeys(group_ids):
        for module in dict.fromkeys(module_names):
            indices = [
                index
                for index, (candidate_group, candidate_module) in enumerate(zip(group_ids, module_names))
                if candidate_group == group_id and candidate_module == module
            ]
            if len(indices) < 2:
                continue
            group_embeddings = embeddings[indices]
            group_mean = group_embeddings.mean(dim=0)
            squared_distances = (group_embeddings - group_mean).pow(2).sum(dim=-1)
            dispersion[indices] = squared_distances.mean()
    return dispersion


def masked_mean_prompt_embeddings(
    hidden_states: torch.Tensor,
    prompt_mask: torch.Tensor,
) -> torch.Tensor:
    if hidden_states.ndim != 3:
        raise ValueError("hidden_states must be three-dimensional")
    if prompt_mask.shape != hidden_states.shape[:2]:
        raise ValueError("prompt_mask must match the first two hidden-state dimensions")
    mask = prompt_mask.to(dtype=hidden_states.dtype, device=hidden_states.device).unsqueeze(-1)
    counts = mask.sum(dim=1).clamp_min(1.0)
    pooled = (hidden_states * mask).sum(dim=1) / counts
    return torch.nn.functional.normalize(pooled, p=2, dim=-1)


def compute_state_gate(dispersion: torch.Tensor, config: MAPOConfig) -> torch.Tensor:
    return torch.reciprocal(1.0 + config.gamma * dispersion)


def compute_mapo_loss(
    current_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    reference_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    advantages: torch.Tensor,
    gates: torch.Tensor,
    module_names: Sequence[str],
    config: MAPOConfig,
    module_token_counts: torch.Tensor | None = None,
) -> torch.Tensor:
    if current_log_probs.shape != old_log_probs.shape or current_log_probs.shape != reference_log_probs.shape:
        raise ValueError("policy log-probability tensors must have identical shapes")
    if response_mask.shape != current_log_probs.shape:
        raise ValueError("response_mask must match policy log-probability tensors")
    if advantages.ndim != 1 or gates.ndim != 1:
        raise ValueError("advantages and gates must be one-dimensional")
    if advantages.shape[0] != current_log_probs.shape[0] or gates.shape[0] != current_log_probs.shape[0]:
        raise ValueError("advantages and gates must match the batch dimension")
    if len(module_names) != current_log_probs.shape[0]:
        raise ValueError("module metadata must match the batch dimension")
    if module_token_counts is not None and module_token_counts.shape != (len(config.modules),):
        raise ValueError("module_token_counts must contain one value per MAPO module")

    ratio = torch.exp(current_log_probs - old_log_probs)
    clipped_ratio = torch.clamp(
        ratio,
        min=1.0 - config.clip_ratio_low,
        max=1.0 + config.clip_ratio_high,
    )
    gated_advantages = (advantages * gates).unsqueeze(-1)
    surrogate = torch.minimum(ratio * gated_advantages, clipped_ratio * gated_advantages)
    kl_penalty = config.kl_coefficient * (current_log_probs - reference_log_probs)
    token_objective = surrogate - kl_penalty
    mask = response_mask.to(dtype=token_objective.dtype)

    losses = []
    for module_index, module in enumerate(config.modules):
        module_mask = mask * torch.tensor(
            [name == module for name in module_names], device=mask.device, dtype=mask.dtype
        ).unsqueeze(-1)
        denominator = (
            module_mask.sum()
            if module_token_counts is None
            else module_token_counts[module_index].to(device=mask.device, dtype=mask.dtype)
        ).clamp_min(1.0)
        losses.append(-(token_objective * module_mask).sum() / denominator)
    return torch.stack(losses).sum()
