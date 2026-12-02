"""Pure routing-decision adapters over a frozen A0 Router posterior.

D0--D4 share the same A0 class/owner posterior and all-expert logit cache.
Only D2 consumes the A0 training-only owner head, as required by its deployment
control.  D3 and D4 mix expert class probabilities, never retrain experts.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from experiments._runtime.evaluation import (
    calibration_ece,
    class_accuracy,
    tensor_sha256,
)
from mosaic_clip.routing.class_marginal_router.model import posterior_logits

DECISIONS = ("D0", "D1", "D2", "D3", "D4")


def decision_prediction(
    *,
    variant: str,
    owner_probability: Tensor,
    class_probability: Tensor,
    owner_training_logits: Tensor,
    all_expert_logits: Tensor,
    owner_map: Tensor,
    candidate_ids: Tensor,
) -> dict[str, Tensor | int | float]:
    if variant not in DECISIONS:
        raise ValueError(f"unsupported decision variant: {variant}")
    owners = int(owner_probability.shape[1])
    if variant == "D2":
        deployed_probability = owner_training_logits.float().softmax(1)
    else:
        deployed_probability = owner_probability.float()
    primary_owner = deployed_probability.argmax(1)
    rows = torch.arange(len(primary_owner), device=primary_owner.device)
    if variant == "D1":
        predicted_class = class_probability.argmax(1)
        primary_owner = owner_map.index_select(0, predicted_class)
    if variant in {"D0", "D1", "D2"}:
        local_prediction = all_expert_logits[rows, primary_owner].argmax(1)
        activated = 1
    else:
        expert_probability = all_expert_logits.float().softmax(2)
        if variant == "D3":
            top = deployed_probability.topk(2, dim=1)
            weights = top.values / top.values.sum(1, keepdim=True).clamp_min(
                torch.finfo(torch.float32).tiny
            )
            selected_probability = expert_probability.gather(
                1,
                top.indices[:, :, None].expand(-1, -1, expert_probability.shape[2]),
            )
            mixture = (selected_probability * weights[:, :, None]).sum(1)
            activated = 2
        else:
            mixture = torch.einsum(
                "no,noc->nc", deployed_probability, expert_probability
            )
            activated = owners
        local_prediction = mixture.argmax(1)
    return {
        "owner_probability": deployed_probability,
        "owner_logits": posterior_logits(deployed_probability),
        "primary_owner": primary_owner,
        "local_prediction": local_prediction,
        "activated_experts": activated,
        "relative_expert_compute": float(activated),
    }


def evaluate_decision(
    *,
    variant: str,
    owner_probability: Tensor,
    class_probability: Tensor,
    owner_training_logits: Tensor,
    all_expert_logits: Tensor,
    owner_map: Tensor,
    candidate_ids: Tensor,
    labels: Tensor,
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    decision = decision_prediction(
        variant=variant,
        owner_probability=owner_probability,
        class_probability=class_probability,
        owner_training_logits=owner_training_logits,
        all_expert_logits=all_expert_logits,
        owner_map=owner_map,
        candidate_ids=candidate_ids,
    )
    selected = decision["primary_owner"]
    owner_logits = decision["owner_logits"]
    deployed_probability = decision["owner_probability"]
    routed_prediction = candidate_ids.index_select(0, decision["local_prediction"])
    target = owner_map.index_select(0, labels)
    rows = torch.arange(len(labels), device=labels.device)
    oracle_logits = all_expert_logits[rows, target]
    oracle_prediction = candidate_ids.index_select(0, oracle_logits.argmax(1))
    classes = int(owner_map.numel())
    target_position = torch.full(
        (classes,), -1, dtype=torch.long, device=labels.device
    )
    target_position[candidate_ids] = torch.arange(
        len(candidate_ids), device=labels.device
    )
    local_truth = target_position.index_select(0, labels)
    by_expert_prediction = all_expert_logits.argmax(2)
    correct_by_expert = by_expert_prediction.eq(local_truth[:, None])
    has_correct = correct_by_expert.any(1)
    first_correct = correct_by_expert.float().argmax(1)
    confidence_fallback = all_expert_logits.max(2).values.argmax(1)
    all_oracle_owner = torch.where(has_correct, first_correct, confidence_fallback)
    all_oracle_position = by_expert_prediction.gather(
        1, all_oracle_owner[:, None]
    ).squeeze(1)
    all_oracle_prediction = candidate_ids.index_select(0, all_oracle_position)
    route_correct = selected.eq(target)
    routed_correct = routed_prediction.eq(labels)
    true_probability = deployed_probability.gather(1, target[:, None]).squeeze(1)
    other = deployed_probability.clone()
    other.scatter_(1, target[:, None], -1.0)
    payload = {
        "label": labels.cpu(),
        "router_prediction": routed_prediction.cpu(),
        "owner_oracle_prediction": oracle_prediction.cpu(),
        "all_expert_oracle_prediction": all_oracle_prediction.cpu(),
        "all_expert_oracle_selected_owner": all_oracle_owner.cpu(),
        "selected_owner": selected.cpu(),
        "owner_logits": owner_logits.cpu(),
        "router_class_accuracy": class_accuracy(
            labels.cpu(), routed_prediction.cpu(), classes
        ),
        "owner_oracle_class_accuracy": class_accuracy(
            labels.cpu(), oracle_prediction.cpu(), classes
        ),
        "all_expert_oracle_class_accuracy": class_accuracy(
            labels.cpu(), all_oracle_prediction.cpu(), classes
        ),
    }
    metrics = {
        "rows": int(len(labels)),
        "owner_top1": 100.0 * float(route_correct.float().mean()),
        "owner_top2": 100.0 * float(
            owner_logits.topk(2, 1).indices.eq(target[:, None]).any(1).float().mean()
        ),
        "owner_nll": float(F.nll_loss(owner_logits.float(), target)),
        "owner_ece": calibration_ece(owner_logits, target),
        "true_owner_margin": float((true_probability - other.max(1).values).mean()),
        "routed_accuracy": 100.0 * float(routed_correct.float().mean()),
        "owner_oracle_accuracy": 100.0 * float(oracle_prediction.eq(labels).float().mean()),
        "all_expert_oracle_accuracy": 100.0 * float(
            all_oracle_prediction.eq(labels).float().mean()
        ),
        "router_gap": 100.0 * float(oracle_prediction.eq(labels).float().mean())
        - 100.0 * float(routed_correct.float().mean()),
        "correct_route_accuracy": (
            100.0 * float(routed_correct[route_correct].float().mean())
            if bool(route_correct.any()) else None
        ),
        "wrong_route_accuracy": (
            100.0 * float(routed_correct[~route_correct].float().mean())
            if bool((~route_correct).any()) else None
        ),
        "owner_oracle_prediction_sha256": tensor_sha256(oracle_prediction),
        "all_expert_oracle_prediction_sha256": tensor_sha256(all_oracle_prediction),
        "activated_experts": int(decision["activated_experts"]),
        "relative_expert_compute": float(decision["relative_expert_compute"]),
    }
    return payload, metrics
