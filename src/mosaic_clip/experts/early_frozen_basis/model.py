"""Protocol-aligned M1 model used by MOSAIC-CLIP Mainline V2."""

from __future__ import annotations

from collections import OrderedDict
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call

from mosaic_clip.models.clip.losses import clip_pair_loss_from_pair_logits
from .shared_basis import FrozenSharedBasisBank
from mosaic_clip.experts.paired_experts.core import (
    MOSAICClipModelCore,
    _ImageEncoder,
    _TextEncoder,
    labels_to_candidate_positions,
)


class EarlyFrozenBasisModel(MOSAICClipModelCore):
    """One warm paired LoRA, then the confirmed hard-owner M1 experts."""

    def __init__(
        self,
        clip_model: nn.Module,
        all_text_tokens: torch.Tensor,
        all_class_order: Sequence[int],
        owner_map: Mapping[int, int],
        variant: str,
        num_experts: int = 10,
    ) -> None:
        if str(variant) != "frozen_shared_basis":
            raise ValueError("only the confirmed M1 frozen_shared_basis is active")
        super().__init__(
            clip_model, all_text_tokens, all_class_order, owner_map,
            num_experts,
        )
        self.variant = str(variant)
        self.expert_bank = FrozenSharedBasisBank(self.clip, num_experts)
        self.expert_branches = ("vision", "text")
        self.transition_metadata: dict = {}

    def trainable_parameters_for(self, expert_id: int | None = None) -> list[nn.Parameter]:
        return self.expert_bank.parameters_for(expert_id)

    def named_trainable_state(self) -> OrderedDict[str, torch.Tensor]:
        return OrderedDict(self.expert_bank.state_dict())

    def _bank_expert(self, expert_id: int | None) -> int | None:
        return expert_id if self.expert_bank.transitioned else None

    def _encode_image(self, images: torch.Tensor, expert_id: int | None) -> torch.Tensor:
        return functional_call(
            _ImageEncoder(self.clip),
            self.expert_bank.overrides(self._bank_expert(expert_id), prefix="clip."),
            (images,), strict=False,
        )

    def _encode_text(self, tokens: torch.Tensor, expert_id: int | None) -> torch.Tensor:
        return functional_call(
            _TextEncoder(self.clip),
            self.expert_bank.overrides(self._bank_expert(expert_id), prefix="clip."),
            (tokens,), strict=False,
        )

    def warm_clip_pair_loss(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        candidate_classes: Sequence[int],
        active_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Canonical symmetric pair loss with optional causal anchor prefix.

        Non-anchor image rows and exposed text classes absent from active
        labels remain numerically present but detached. The pair matrix stays
        B-by-B and duplicate sample-label columns are retained.
        """
        if self.expert_bank.transitioned:
            raise RuntimeError("warm loss is unavailable after transition")
        if active_mask is None:
            active_mask = torch.ones_like(labels, dtype=torch.bool)
        active_mask = active_mask.to(device=labels.device, dtype=torch.bool)
        anchors = torch.nonzero(active_mask, as_tuple=False).flatten()
        if not anchors.numel():
            raise ValueError("warm loss requires at least one active sample")
        tokens = self.candidate_tokens(candidate_classes)
        local = labels_to_candidate_positions(labels, candidate_classes)
        image_live = F.normalize(self._encode_image(images, None), dim=-1)
        text_live = F.normalize(self._encode_text(tokens, None), dim=-1)
        image = torch.where(active_mask[:, None], image_live, image_live.detach())
        active_classes = torch.zeros(len(candidate_classes), dtype=torch.bool, device=labels.device)
        active_classes.index_fill_(0, local.index_select(0, anchors).unique(), True)
        text = torch.where(active_classes[:, None], text_live, text_live.detach())
        logits = self.clip.logit_scale.exp() * image @ text.t()
        pair = logits.index_select(1, local)
        loss = clip_pair_loss_from_pair_logits(pair, anchor_indices=anchors)
        return loss, logits, image, text, anchors

    @torch.no_grad()
    def transition(
        self,
        *,
        sample_index: int,
        exposed_classes: Sequence[int],
        mature_classes: Sequence[int],
    ) -> dict:
        errors = self.expert_bank.transition()
        self.transition_metadata = {
            "freeze_sample_index": int(sample_index),
            "freeze_exposed_classes": [int(x) for x in exposed_classes],
            "freeze_mature_classes": [int(x) for x in mature_classes],
            "canonicalization_max_abs": max(errors.values(), default=0.0),
            "canonicalization_by_module": errors,
            "shared_basis_hash": self.expert_bank.shared_basis_hash(),
        }
        return dict(self.transition_metadata)

    def parameter_counts(self) -> dict:
        counts = self.expert_bank.counts()
        factors = (
            self.expert_bank._named(self.expert_bank.shared_a)
            if self.expert_bank.transitioned and self.expert_bank.shared_a is not None
            else self.expert_bank._named(self.expert_bank.warm)
        )
        first_a = next(value for name, value in factors.items() if name.endswith("lora_A"))
        rank = int(first_a.shape[0])
        counts.update({
            "variant": self.variant,
            "transitioned": bool(self.expert_bank.transitioned),
            "active_rank": rank,
            "lora_scaling": 1.0 / float(rank),
            "total_model_parameters": int(sum(parameter.numel() for parameter in self.parameters())),
            "logit_scale_parameters": 0,
        })
        return counts
