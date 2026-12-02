"""Registered Router-only ablation models, training, and deployment adapters."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mosaic_clip.routing.class_marginal_router.model import (
    ClassMarginalRouter,
    class_posterior_owner_marginal,
    masked_class_cross_entropy,
    posterior_logits,
)


EVIDENCE_BLOCKS = {
    "F0": ("F", "V", "S"),
    "F1": ("F",),
    "F4": ("V", "S"),
}


def select_evidence(
    value: Tensor, valid: Tensor, classes: int, variant: str
) -> tuple[Tensor, Tensor, dict[str, Any]]:
    evidence_variant = variant if variant in EVIDENCE_BLOCKS else "F0"
    blocks = EVIDENCE_BLOCKS[evidence_variant]
    spans = {
        "F": (0, 768),
        "V": (768, 768 + int(classes)),
        "S": (768 + int(classes), 768 + 2 * int(classes)),
    }
    expected = 768 + 2 * int(classes)
    if value.shape[1] != expected or valid.shape != value.shape:
        raise RuntimeError("Stage-2 FVS tensor shape differs from the registered schema")
    index = torch.cat([
        torch.arange(spans[name][0], spans[name][1], device=value.device)
        for name in blocks
    ])
    return (
        value.index_select(1, index).contiguous(),
        valid.index_select(1, index).contiguous(),
        {
            "variant": evidence_variant,
            "blocks": list(blocks),
            "canonical_spans": spans,
            "dimension": int(index.numel()),
        },
    )


class LinearHeads(nn.Module):
    def __init__(self, dimension: int, owners: int, classes: int) -> None:
        super().__init__()
        self.owner_head = nn.Linear(dimension, owners)
        self.class_head = nn.Linear(dimension, classes)

    def forward(self, value: Tensor) -> Tensor:
        return self.owner_head(value.float())

    def training_logits(self, value: Tensor):
        hidden = value.float()
        return self.owner_head(hidden), self.class_head(hidden), hidden


class DirectOwnerRouter(nn.Module):
    def __init__(
        self, dimension: int, hidden: int, owners: int, dropout: float
    ) -> None:
        super().__init__()
        self.trunk = nn.Linear(dimension, hidden)
        self.owner_head = nn.Linear(hidden, owners)
        self.dropout = nn.Identity() if dropout == 0 else nn.Dropout(dropout)

    def hidden(self, value: Tensor) -> Tensor:
        return self.dropout(F.gelu(self.trunk(value.float())))

    def forward(self, value: Tensor) -> Tensor:
        return self.owner_head(self.hidden(value))

    def training_logits(self, value: Tensor):
        hidden = self.hidden(value)
        return self.owner_head(hidden), None, hidden


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def fresh_model(
    *,
    architecture: str,
    device: torch.device,
    seed: int,
    dimension: int,
    hidden: int,
    owners: int,
    classes: int,
    dropout: float,
) -> tuple[nn.Module, dict[str, Any]]:
    rng_device = (
        device.index
        if device.type == "cuda" and device.index is not None
        else torch.cuda.current_device()
    )
    with torch.random.fork_rng(devices=[rng_device]):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if architecture == "canonical":
            model = ClassMarginalRouter(
                input_dimension=dimension,
                hidden=hidden,
                owners=owners,
                classes=classes,
                dropout=dropout,
            )
            details = {"hidden": hidden}
        elif architecture == "linear":
            model = LinearHeads(dimension, owners, classes)
            details = {"hidden": None}
        elif architecture == "direct_owner":
            model = DirectOwnerRouter(dimension, hidden, owners, dropout)
            details = {"hidden": hidden}
        else:
            raise ValueError(f"unsupported registered ablation architecture: {architecture}")
    model = model.to(device)
    details["parameters"] = parameter_count(model)
    return model, details


def _validation_owner_ce(
    model: nn.Module, value: Tensor, target: Tensor, batch_size: int
) -> float:
    model.eval()
    total = 0.0
    with torch.inference_mode():
        for x, y in zip(value.split(batch_size), target.split(batch_size)):
            total += float(F.cross_entropy(model(x), y, reduction="sum"))
    return total / len(target)


@dataclass(frozen=True)
class TrainingVariant:
    architecture: str
    objective: str
    memory: str = "cumulative"
    deployment: str = "marginal"


VARIANTS = {
    "F0": TrainingVariant("canonical", "joint"),
    "F1": TrainingVariant("canonical", "joint"),
    "F4": TrainingVariant("canonical", "joint"),
    "R1": TrainingVariant("linear", "joint"),
    "R2": TrainingVariant("direct_owner", "owner", deployment="direct_owner"),
    "T1": TrainingVariant("canonical", "owner"),
    "T2": TrainingVariant("canonical", "class"),
}


def memory_rows(
    *,
    mode: str,
    fit: Tensor,
    labels: Tensor,
    arrival: Tensor,
    session_id: int,
    seed: int,
) -> Tensor:
    del labels, arrival, session_id, seed
    if mode != "cumulative":
        raise ValueError(f"unsupported release memory mode: {mode}")
    return torch.nonzero(fit, as_tuple=False).flatten()


def train_variant(
    *,
    variant: str,
    value: Tensor,
    owner_target: Tensor,
    class_target: Tensor,
    exposure: Tensor,
    class_to_owner: Tensor | None = None,
    fit_rows: Tensor,
    val_rows: Tensor,
    seed: int,
    session_id: int,
    training: Mapping[str, Any],
    owners: int,
    classes: int,
    hidden: int,
    dropout: float,
    label_smoothing: float,
    lambda_class: float,
) -> tuple[nn.Module, dict[str, Any]]:
    del class_to_owner
    specification = VARIANTS[variant]
    model, architecture_report = fresh_model(
        architecture=specification.architecture,
        device=value.device,
        seed=seed,
        dimension=int(value.shape[1]),
        hidden=hidden,
        owners=owners,
        classes=classes,
        dropout=dropout,
    )
    if specification.objective == "owner":
        parameters = [
            parameter
            for name, parameter in model.named_parameters()
            if "class_head" not in name
        ]
    elif specification.objective == "class":
        parameters = [
            parameter
            for name, parameter in model.named_parameters()
            if "owner_head" not in name
        ]
    else:
        parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    generator = torch.Generator(device=value.device)
    generator.manual_seed(int(seed) + 1907)
    best_state = None
    best_epoch = -1
    best_val = math.inf
    stale = 0
    history = []
    maximum = int(training["max_epochs"])
    batch_size = int(training["batch_size"])
    for epoch in range(1, maximum + 1):
        epoch_seed = int(seed) + (int(session_id) + 1) * 10000 + epoch
        torch.manual_seed(epoch_seed)
        torch.cuda.manual_seed_all(epoch_seed)
        model.train()
        order = fit_rows.index_select(
            0,
            torch.randperm(
                len(fit_rows), generator=generator, device=value.device
            ),
        )
        owner_sum = class_sum = total_sum = 0.0
        for rows in order.split(batch_size):
            owner_logits, class_logits, _ = model.training_logits(
                value.index_select(0, rows)
            )
            owner_loss = F.cross_entropy(
                owner_logits, owner_target.index_select(0, rows)
            )
            class_loss = None
            if class_logits is not None and specification.objective != "owner":
                class_loss, _ = masked_class_cross_entropy(
                    class_logits,
                    class_target.index_select(0, rows),
                    exposure,
                    label_smoothing=label_smoothing,
                )
            if specification.objective == "owner":
                loss = owner_loss
            elif specification.objective == "class":
                assert class_loss is not None
                loss = class_loss
            else:
                assert class_loss is not None
                loss = owner_loss + float(lambda_class) * class_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_sum += float(loss.detach()) * len(rows)
            owner_sum += float(owner_loss.detach()) * len(rows)
            if class_loss is not None:
                class_sum += float(class_loss.detach()) * len(rows)
        current = _validation_owner_ce(
            model,
            value.index_select(0, val_rows),
            owner_target.index_select(0, val_rows),
            batch_size,
        )
        history.append({
            "epoch": epoch,
            "train_total_loss": total_sum / len(order),
            "train_owner_cross_entropy": owner_sum / len(order),
            "train_exposed_class_cross_entropy": (
                class_sum / len(order) if class_sum else None
            ),
            "VAL_owner_cross_entropy": current,
        })
        if current < best_val - 1e-8:
            best_val = current
            best_epoch = epoch
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
        if epoch >= int(training["min_epochs"]) and stale >= int(
            training["patience"]
        ):
            break
    if best_state is None:
        raise RuntimeError("Router ablation selection produced no checkpoint")
    model.load_state_dict(best_state, strict=True)
    return model, {
        "variant": variant,
        "architecture": specification.architecture,
        "objective": specification.objective,
        "memory": specification.memory,
        "deployment": specification.deployment,
        "architecture_report": architecture_report,
        "optimizer_topology": "single_adamw",
        "best_epoch": best_epoch,
        "best_VAL_owner_cross_entropy": best_val,
        "epochs_ran": len(history),
        "optimizer_steps": sum(
            math.ceil(len(fit_rows) / batch_size) for _ in history
        ),
        "fit_rows": int(len(fit_rows)),
        "history": history,
    }


def deployment(
    *,
    model: nn.Module,
    value: Tensor,
    exposure: Tensor,
    owner_map: Tensor,
    mode: str,
) -> dict[str, Tensor]:
    owners = int(owner_map.max()) + 1
    owner_logits, class_logits, _ = model.training_logits(value)
    if mode == "direct_owner":
        probability = owner_logits.float().softmax(1)
        return {
            "owner_logits": probability.clamp_min(
                torch.finfo(torch.float32).tiny
            ).log(),
            "owner_probability": probability,
            "hard_owner": probability.argmax(1),
            "class_logits": class_logits,
        }
    if class_logits is None:
        raise RuntimeError("class-mediated deployment lacks a class head")
    owner_probability, class_probability = class_posterior_owner_marginal(
        class_logits, exposure, owner_map, owners
    )
    predicted_class = class_probability.argmax(1)
    hard_class_owner = owner_map.index_select(0, predicted_class)
    marginal_owner = owner_probability.argmax(1)
    owner_head_owner = owner_logits.argmax(1)
    hard_owner = hard_class_owner if mode == "hard_class" else marginal_owner
    return {
        "owner_logits": posterior_logits(owner_probability),
        "owner_probability": owner_probability,
        "hard_owner": hard_owner,
        "hard_class_owner": hard_class_owner,
        "marginal_owner": marginal_owner,
        "owner_head_owner": owner_head_owner,
        "owner_head_logits": owner_logits,
        "class_logits": class_logits,
        "class_probability": class_probability,
    }
