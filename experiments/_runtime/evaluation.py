"""Dataset-dynamic copy of the frozen session-end Router evaluator.

Only the class-vector width is generalized from CIFAR-100 to the class count
encoded by the current owner map.  Deployment, Oracle, and aggregation
semantics are otherwise identical to the accepted evaluator.
"""

from __future__ import annotations

import hashlib
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from mosaic_clip.evaluation.metrics import SessionEvaluator, five_metrics
from mosaic_clip.routing.class_marginal_router.model import deployment_outputs


def tensor_sha256(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def class_accuracy(label: torch.Tensor, prediction: torch.Tensor, classes: int) -> torch.Tensor:
    result = torch.zeros(int(classes), dtype=torch.float32)
    for class_id in label.unique().tolist():
        rows = label.eq(int(class_id))
        result[int(class_id)] = 100.0 * prediction[rows].eq(label[rows]).float().mean()
    return result


def calibration_ece(log_probability: torch.Tensor, target: torch.Tensor, bins: int = 15) -> float:
    probability = log_probability.float().softmax(1)
    confidence, prediction = probability.max(1)
    correct = prediction.eq(target).float()
    edges = torch.linspace(0, 1, int(bins) + 1, device=probability.device)
    result = 0.0
    for index in range(int(bins)):
        rows = confidence.ge(edges[index]) & (
            confidence.le(edges[index + 1]) if index == bins - 1 else confidence.lt(edges[index + 1])
        )
        if bool(rows.any()):
            result += float(rows.float().mean()) * abs(
                float(correct[rows].mean()) - float(confidence[rows].mean())
            )
    return result


@torch.inference_mode()
def evaluate_session(
    *,
    architecture: str,
    model,
    value: torch.Tensor,
    frozen_clip_logits: torch.Tensor,
    cache: dict[str, Any],
    exposure: torch.Tensor,
    owner_map: torch.Tensor,
    candidates: Sequence[int],
    batch_size: int,
    decision_mode: str = "marginalization",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    if architecture != "vanilla":
        raise ValueError("The release mainline supports only the frozen vanilla Router")
    classes = int(owner_map.numel())
    owners = int(owner_map.max()) + 1
    labels = cache["label"].long().to(value.device)
    candidate_ids = torch.tensor(list(map(int, candidates)), dtype=torch.long, device=value.device)
    all_logits = cache["all_expert_logits"].float().to(value.device)
    if all_logits.shape != (len(labels), owners, len(candidate_ids)):
        raise RuntimeError("expert-logit cache has incompatible dataset/session dimensions")
    owner_logit_parts = []
    selected_parts = []
    for start in range(0, len(value), int(batch_size)):
        stop = min(len(value), start + int(batch_size))
        route = deployment_outputs(
            model, value[start:stop], exposure, owner_map, owners=owners,
            decision_mode=decision_mode,
        )
        owner_logit_parts.append(route["owner_logits"].cpu())
        selected_parts.append(route["hard_owner"].cpu())
    owner_logits = torch.cat(owner_logit_parts).to(value.device)
    selected = torch.cat(selected_parts).to(value.device)
    target = owner_map.index_select(0, labels)
    rows = torch.arange(len(labels), device=value.device)
    routed_logits = all_logits[rows, selected]
    oracle_logits = all_logits[rows, target]
    routed_prediction = candidate_ids.index_select(0, routed_logits.argmax(1))
    oracle_prediction = candidate_ids.index_select(0, oracle_logits.argmax(1))
    target_position = torch.full((classes,), -1, dtype=torch.long, device=value.device)
    target_position[candidate_ids] = torch.arange(len(candidate_ids), device=value.device)
    local_truth = target_position.index_select(0, labels)
    by_expert_prediction = all_logits.argmax(2)
    correct_by_expert = by_expert_prediction.eq(local_truth[:, None])
    has_correct = correct_by_expert.any(1)
    first_correct = correct_by_expert.float().argmax(1)
    confidence_fallback = all_logits.max(2).values.argmax(1)
    all_oracle_owner = torch.where(has_correct, first_correct, confidence_fallback)
    all_oracle_position = by_expert_prediction.gather(1, all_oracle_owner[:, None]).squeeze(1)
    all_oracle_prediction = candidate_ids.index_select(0, all_oracle_position)
    route_correct = selected.eq(target)
    routed_correct = routed_prediction.eq(labels)
    probability = owner_logits.float().softmax(1)
    true_probability = probability.gather(1, target[:, None]).squeeze(1)
    other = probability.clone()
    other.scatter_(1, target[:, None], -1.0)
    payload = {
        "label": labels.cpu(),
        "router_prediction": routed_prediction.cpu(),
        "owner_oracle_prediction": oracle_prediction.cpu(),
        "all_expert_oracle_prediction": all_oracle_prediction.cpu(),
        "all_expert_oracle_selected_owner": all_oracle_owner.cpu(),
        "selected_owner": selected.cpu(),
        "owner_logits": owner_logits.cpu(),
        "router_class_accuracy": class_accuracy(labels.cpu(), routed_prediction.cpu(), classes),
        "owner_oracle_class_accuracy": class_accuracy(labels.cpu(), oracle_prediction.cpu(), classes),
        "all_expert_oracle_class_accuracy": class_accuracy(
            labels.cpu(), all_oracle_prediction.cpu(), classes
        ),
    }
    metrics = {
        "rows": int(len(labels)),
        "decision_mode": str(decision_mode),
        "owner_top1": 100.0 * float(route_correct.float().mean()),
        "owner_top2": 100.0 * float(
            owner_logits.topk(2, dim=1).indices.eq(target[:, None]).any(1).float().mean()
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
    }
    return payload, metrics


def _curve(values: Sequence[float], progress: Sequence[int]) -> dict[str, Any]:
    y = np.asarray(values, dtype=np.float64)
    x = np.asarray(progress, dtype=np.float64)
    auc = float(np.sum(np.diff(x) * (y[:-1] + y[1:]) * 0.5) / (x[-1] - x[0]))
    return {"Avg": float(y.mean()), "AUC": auc, "Final": float(y[-1]), "per_session": y.tolist()}

def _optional_mean(values: Sequence[float | None]) -> float | None:
    defined = [float(value) for value in values if value is not None]
    return float(np.mean(defined)) if defined else None



def aggregate(
    *,
    metrics: list[dict[str, Any]],
    predictions: list[dict[str, torch.Tensor]],
    plan: Sequence[Sequence[int]],
    progress: Sequence[int],
    owner_map: Sequence[int],
) -> dict[str, Any]:
    routed = SessionEvaluator(plan, stream_progress=progress).aggregate(
        predictions, class_to_owner=owner_map
    )
    oracle = five_metrics(
        [row["owner_oracle_accuracy"] for row in metrics],
        np.stack([row["owner_oracle_class_accuracy"].numpy() for row in predictions]),
        plan,
        progress,
    )
    all_oracle = five_metrics(
        [row["all_expert_oracle_accuracy"] for row in metrics],
        np.stack([row["all_expert_oracle_class_accuracy"].numpy() for row in predictions]),
        plan,
        progress,
    )
    correct = [row["correct_route_accuracy"] for row in metrics]
    wrong = [row["wrong_route_accuracy"] for row in metrics]
    return {
        "Owner_Top1": _curve([row["owner_top1"] for row in metrics], progress),
        "Owner_Top2_Final": float(metrics[-1]["owner_top2"]),
        "Owner_NLL": {
            "Avg": float(np.mean([row["owner_nll"] for row in metrics])),
            "Final": float(metrics[-1]["owner_nll"]),
            "per_session": [row["owner_nll"] for row in metrics],
        },
        "Owner_ECE": {
            "Avg": float(np.mean([row["owner_ece"] for row in metrics])),
            "Final": float(metrics[-1]["owner_ece"]),
            "per_session": [row["owner_ece"] for row in metrics],
        },
        "Routed": routed,
        "Owner_Oracle": oracle,
        "All_Expert_Oracle": all_oracle,
        "Router_Gap_Avg": float(oracle["Acc_avg"] - routed["Acc_avg"]),
        "Router_Gap_Final": float(oracle["Acc_fin"] - routed["Acc_fin"]),
        "correct_route_accuracy": {"Avg": _optional_mean(correct), "per_session": correct},
        "wrong_route_accuracy": {"Avg": _optional_mean(wrong), "per_session": wrong},
        "per_session": metrics,
    }
