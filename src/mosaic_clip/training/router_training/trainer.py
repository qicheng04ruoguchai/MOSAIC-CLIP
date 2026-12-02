"""Session-wise causal offline-decoupled Released Router training.

Source: ``released reference implementation`` lines 559-791.
Selection uses cumulative FIT only; final refit uses cumulative FIT+VAL.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import Tensor

from mosaic_clip.routing.class_marginal_router.model import (
    fresh_class_marginal_router,
    masked_class_cross_entropy,
)


def _validation_owner_ce(model, value: Tensor, target: Tensor, batch_size: int) -> float:
    model.eval()
    total = 0.0
    with torch.inference_mode():
        for x, y in zip(value.split(batch_size), target.split(batch_size)):
            total += float(F.cross_entropy(model(x), y, reduction="sum"))
    return total / len(target)


def train_class_marginal_router(
    *,
    value: Tensor,
    owner_target: Tensor,
    class_target: Tensor,
    exposure: Tensor,
    seed: int,
    session_id: int,
    training: Mapping[str, Any],
    epochs: int | None,
    val_value: Tensor | None = None,
    val_owner: Tensor | None = None,
    lambda_class: float = 0.25,
    sampling: str = "natural_cumulative",
    session_target: Tensor | None = None,
    current_session_multiplier: float = 1.0,
    owners: int | None = None,
    hidden: int = 512,
    dropout: float = 0.0,
    label_smoothing: float = 0.0,
):
    if value.device.type != "cuda":
        raise RuntimeError("Released Router training requires a CUDA device")
    if sampling != "natural_cumulative" or float(current_session_multiplier) != 1.0:
        raise ValueError("the release Router supports only natural cumulative sampling")
    model = fresh_class_marginal_router(
        value.device,
        seed,
        input_dimension=int(value.shape[1]),
        hidden=int(hidden),
        owners=(
            int(owner_target.max().item()) + 1 if owners is None else int(owners)
        ),
        classes=int(exposure.numel()),
        dropout=float(dropout),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    generator = torch.Generator(device=value.device)
    generator.manual_seed(int(seed) + int(training["shuffle_generator_seed_offset"]))
    maximum = int(training["max_epochs"]) if epochs is None else int(epochs)
    best_state = None
    best_epoch = -1
    best_val = math.inf
    stale = 0
    history = []
    future_mask_exact = True
    for epoch in range(1, maximum + 1):
        epoch_seed = int(seed) + (int(session_id) + 1) * 10000 + epoch
        torch.manual_seed(epoch_seed)
        torch.cuda.manual_seed_all(epoch_seed)
        model.train()
        order = torch.randperm(len(value), generator=generator, device=value.device)
        total_sum = owner_sum = class_sum = 0.0
        for rows in order.split(int(training["batch_size"])):
            owner_logits, class_logits, _hidden = model.training_logits(value.index_select(0, rows))
            owner_loss = F.cross_entropy(owner_logits, owner_target.index_select(0, rows))
            class_loss, masked = masked_class_cross_entropy(
                class_logits,
                class_target.index_select(0, rows),
                exposure,
                label_smoothing=float(label_smoothing),
            )
            future_mask_exact &= bool(torch.isneginf(masked[:, ~exposure]).all())
            loss = owner_loss + float(lambda_class) * class_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_sum += float(loss.detach()) * len(rows)
            owner_sum += float(owner_loss.detach()) * len(rows)
            class_sum += float(class_loss.detach()) * len(rows)
        row = {
            "epoch": epoch,
            "train_total_loss": total_sum / len(value),
            "train_owner_cross_entropy": owner_sum / len(value),
            "train_exposed_class_cross_entropy": class_sum / len(value),
        }
        if epochs is None:
            if val_value is None or val_owner is None:
                raise ValueError("development selection requires VAL owner targets")
            current = _validation_owner_ce(model, val_value, val_owner, int(training["batch_size"]))
            row["VAL_owner_cross_entropy"] = current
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
        history.append(row)
        if epochs is None and epoch >= int(training["min_epochs"]) \
                and stale >= int(training["patience"]):
            break
    if epochs is None:
        if best_state is None or best_epoch < 1:
            raise RuntimeError("Released Router selection produced no checkpoint")
        model.load_state_dict(best_state, strict=True)
    else:
        best_epoch = maximum
        best_val = math.nan
    return model, {
        "best_epoch": best_epoch,
        "best_VAL_owner_cross_entropy": best_val,
        "router_variant": "release_class_supervision",
        "owner_head_target": "owner",
        "class_head_target": "class",
        "fine_grained_class_ce": True,
        "epochs_ran": len(history),
        "history": history,
        "future_class_mask_exact_every_batch": future_mask_exact,
        "sampling": sampling,
        "current_session_multiplier": float(current_session_multiplier),
        "hidden": int(hidden),
        "dropout": float(dropout),
        "label_smoothing": float(label_smoothing),
    }
