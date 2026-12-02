"""Released class-posterior owner-marginal Router.

Source segments:
- ``released Router implementation`` lines 124-217;
- ``released deployment implementation`` lines 129-152 and 1665-1686.

The module names are public, while parameter construction order and state-dict
keys remain byte-compatible with the frozen checkpoints.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def exposed_class_mask(
    candidates: Sequence[int], classes: int = 100, device: torch.device | str | None = None
) -> Tensor:
    result = torch.zeros(int(classes), dtype=torch.bool, device=device)
    result[torch.tensor(list(map(int, candidates)), dtype=torch.long, device=device)] = True
    return result


class ClassMarginalRouter(nn.Module):
    """Shared trunk with training-only owner head and deployable class head."""

    def __init__(
        self,
        input_dimension: int = 1749,
        hidden: int = 512,
        owners: int = 10,
        classes: int = 100,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.trunk = nn.Linear(int(input_dimension), int(hidden))
        self.owner_head = nn.Linear(int(hidden), int(owners))
        self.class_head = nn.Linear(int(hidden), int(classes))
        self.dropout = nn.Identity() if float(dropout) == 0.0 else nn.Dropout(float(dropout))

    def hidden(self, value: Tensor) -> Tensor:
        return self.dropout(F.gelu(self.trunk(value.float())))

    def forward(self, value: Tensor) -> Tensor:
        return self.owner_head(self.hidden(value))

    def training_logits(self, value: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        hidden = self.hidden(value)
        return self.owner_head(hidden), self.class_head(hidden), hidden

    def load_canonical_state(self, state: Mapping[str, Tensor]) -> None:
        self.trunk.load_state_dict({"weight": state["net.0.weight"], "bias": state["net.0.bias"]})
        self.owner_head.load_state_dict(
            {"weight": state["net.2.weight"], "bias": state["net.2.bias"]}
        )

    def canonical_state(self) -> dict[str, Tensor]:
        return {
            "net.0.weight": self.trunk.weight.detach().cpu().clone(),
            "net.0.bias": self.trunk.bias.detach().cpu().clone(),
            "net.2.weight": self.owner_head.weight.detach().cpu().clone(),
            "net.2.bias": self.owner_head.bias.detach().cpu().clone(),
        }


def fresh_class_marginal_router(
    device: torch.device,
    seed: int,
    *,
    input_dimension: int = 1749,
    hidden: int = 512,
    owners: int = 10,
    classes: int = 100,
    dropout: float = 0.0,
) -> ClassMarginalRouter:
    rng_device = device.index if device.type == "cuda" and device.index is not None else (
        torch.cuda.current_device() if device.type == "cuda" else None
    )
    devices = [] if rng_device is None else [rng_device]
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
        model = ClassMarginalRouter(
            input_dimension=input_dimension,
            hidden=hidden,
            owners=owners,
            classes=classes,
            dropout=dropout,
        ).to(device)
    return model


def masked_class_cross_entropy(
    class_logits: Tensor, labels: Tensor, exposure: Tensor, label_smoothing: float = 0.0
) -> tuple[Tensor, Tensor]:
    labels = labels.long()
    exposure = exposure.bool().to(class_logits.device)
    if exposure.ndim != 1 or exposure.numel() != class_logits.shape[1]:
        raise ValueError("class exposure shape differs")
    if not bool(exposure.index_select(0, labels).all()):
        raise ValueError("true class is outside the current exposed-class set")
    masked = class_logits.masked_fill(~exposure[None, :], -torch.inf)
    return F.cross_entropy(masked, labels, label_smoothing=float(label_smoothing)), masked

def mapped_owner_log_probability(
    class_logits: Tensor,
    exposure: Tensor,
    class_to_owner: Tensor,
    owners: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Aggregate exposed-class logits into owner log-probabilities.

    This is the grouped-log-sum-exp equivalent of applying an exposed-class
    softmax and summing the resulting probabilities by immutable owner.
    Owners without an exposed class receive ``-inf`` and therefore cannot be
    selected by the marginal owner readout.
    """

    exposure = exposure.bool().to(class_logits.device)
    class_to_owner = class_to_owner.long().to(class_logits.device)
    if exposure.ndim != 1 or exposure.numel() != class_logits.shape[1]:
        raise ValueError("class exposure shape differs")
    if class_to_owner.ndim != 1 or class_to_owner.numel() != class_logits.shape[1]:
        raise ValueError("class-to-owner mapping shape differs")
    owner_count = (
        int(class_to_owner.max().item()) + 1 if owners is None else int(owners)
    )
    if owner_count <= 0 or bool(class_to_owner.lt(0).any()) or bool(
        class_to_owner.ge(owner_count).any()
    ):
        raise ValueError("class-to-owner mapping is outside the owner range")
    masked = class_logits.float().masked_fill(~exposure[None, :], -torch.inf)
    denominator = torch.logsumexp(masked, dim=1)
    if bool(torch.isneginf(denominator).any()):
        raise ValueError("mapped-owner aggregation has no exposed class")
    grouped = []
    for owner in range(owner_count):
        columns = exposure & class_to_owner.eq(owner)
        if bool(columns.any()):
            grouped.append(torch.logsumexp(masked[:, columns], dim=1))
        else:
            grouped.append(masked.new_full((len(masked),), -torch.inf))
    return torch.stack(grouped, dim=1) - denominator[:, None], masked


def mapped_owner_cross_entropy(
    class_logits: Tensor,
    owner_target: Tensor,
    exposure: Tensor,
    class_to_owner: Tensor,
    owners: int | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Owner-level CE on the class head without true-class supervision."""

    log_probability, masked = mapped_owner_log_probability(
        class_logits,
        exposure,
        class_to_owner,
        owners=owners,
    )
    owner_target = owner_target.long().to(class_logits.device)
    if not bool(torch.isfinite(log_probability.gather(1, owner_target[:, None])).all()):
        raise ValueError("target owner has no exposed class")
    return F.nll_loss(log_probability, owner_target), log_probability, masked



def class_posterior_owner_marginal(
    class_logits: Tensor, exposure: Tensor, class_to_owner: Tensor, owners: int = 10
) -> tuple[Tensor, Tensor]:
    exposure = exposure.bool().to(class_logits.device)
    if exposure.ndim != 1 or exposure.numel() != class_logits.shape[1]:
        raise ValueError("class exposure shape differs")
    masked = class_logits.float().masked_fill(~exposure[None, :], -torch.inf)
    class_probability = masked.softmax(1)
    if bool(class_probability[:, ~exposure].ne(0).any()):
        raise AssertionError("future class has non-zero probability")
    owner_probability = class_probability.new_zeros((len(class_probability), int(owners)))
    owner_probability.scatter_add_(
        1,
        class_to_owner.to(class_logits.device)[None, :].expand(len(class_probability), -1),
        class_probability,
    )
    if not torch.allclose(
        owner_probability.sum(1),
        torch.ones(len(owner_probability), device=owner_probability.device),
        atol=2e-6,
        rtol=0.0,
    ):
        raise AssertionError("class-to-owner marginal does not sum to one")
    return owner_probability, class_probability


def posterior_logits(owner_probability: Tensor) -> Tensor:
    return owner_probability.float().clamp_min(torch.finfo(torch.float32).tiny).log()


DECISION_MODES = ("marginalization", "hard_class_mapping")


def deployment_outputs(
    model: ClassMarginalRouter,
    value: Tensor,
    exposure: Tensor,
    class_to_owner: Tensor,
    owners: int = 10,
    decision_mode: str = "marginalization",
) -> dict[str, Tensor | str]:
    owner_logits, class_logits, hidden = model.training_logits(value)
    owner_probability, class_probability = class_posterior_owner_marginal(
        class_logits, exposure, class_to_owner, owners
    )
    mode = str(decision_mode).lower()
    if mode not in DECISION_MODES:
        raise ValueError(f"unsupported Router decision_mode: {decision_mode}")
    predicted_class = class_probability.argmax(1)
    hard_owner = (
        class_to_owner.to(class_probability.device).index_select(0, predicted_class)
        if mode == "hard_class_mapping"
        else owner_probability.argmax(1)
    )
    return {
        "standardized_f7": value,
        "hidden": hidden,
        "owner_logits_training_only": owner_logits,
        "class_logits": class_logits,
        "class_posterior": class_probability,
        "owner_posterior": owner_probability,
        "owner_logits": posterior_logits(owner_probability),
        "predicted_class": predicted_class,
        "hard_owner": hard_owner,
        "decision_mode": mode,
    }


def load_frozen_router(
    checkpoint: str | Path,
    *,
    device: torch.device | str = "cpu",
) -> tuple[ClassMarginalRouter, dict[str, Any]]:
    payload = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
    state = payload.get("model_state", payload)
    trunk_weight = state["trunk.weight"]
    owner_weight = state["owner_head.weight"]
    class_weight = state["class_head.weight"]
    model = ClassMarginalRouter(
        input_dimension=int(trunk_weight.shape[1]),
        hidden=int(trunk_weight.shape[0]),
        owners=int(owner_weight.shape[0]),
        classes=int(class_weight.shape[0]),
        dropout=0.0,
    )
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, payload
