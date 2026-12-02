"""Shared model protocol for the confirmed MOSAIC-CLIP M1 implementation."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from mosaic_clip.models.clip.losses import clip_pair_loss_from_pair_logits


def ordered_exposed_classes(
    session_plan: Sequence[Sequence[int]], session_id: int
) -> list[int]:
    ordered: list[int] = []
    seen: set[int] = set()
    for sid in range(int(session_id) + 1):
        for class_id in session_plan[sid]:
            value = int(class_id)
            if value not in seen:
                ordered.append(value)
                seen.add(value)
    return ordered


def labels_to_candidate_positions(
    labels: torch.Tensor, candidate_classes: Sequence[int]
) -> torch.Tensor:
    mapping = {int(class_id): index for index, class_id in enumerate(candidate_classes)}
    try:
        local = [mapping[int(label)] for label in labels.detach().cpu().tolist()]
    except KeyError as exc:
        raise ValueError(f"label {exc.args[0]} is outside the candidate set") from exc
    return torch.tensor(local, dtype=torch.long, device=labels.device)


class _ImageEncoder(nn.Module):
    def __init__(self, clip_model: nn.Module) -> None:
        super().__init__()
        self.clip = clip_model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.clip.encode_image(images)


class _TextEncoder(nn.Module):
    def __init__(self, clip_model: nn.Module) -> None:
        super().__init__()
        self.clip = clip_model

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.clip.encode_text(tokens)


class MOSAICClipModelCore(nn.Module):
    """Token/owner state and paired-loss plumbing; M1 supplies all encoders."""

    def __init__(
        self,
        clip_model: nn.Module,
        all_text_tokens: torch.Tensor,
        all_class_order: Sequence[int],
        owner_map: Mapping[int, int],
        num_experts: int = 10,
    ) -> None:
        super().__init__()
        num_classes = len(all_class_order)
        if num_classes < 2 or set(map(int, all_class_order)) != set(range(num_classes)):
            raise ValueError("all_class_order must contain every contiguous class index exactly once")
        if int(all_text_tokens.shape[0]) != num_classes:
            raise ValueError("all_text_tokens must contain one prompt per class")
        if set(map(int, owner_map)) != set(range(num_classes)):
            raise ValueError("owner_map must cover the complete class universe")
        if any(not 0 <= int(owner_map[c]) < int(num_experts) for c in range(num_classes)):
            raise ValueError("owner_map contains an expert outside the configured bank")
        self.clip = clip_model
        self.num_experts = int(num_experts)
        self.num_classes = int(num_classes)
        self.all_class_order = tuple(map(int, all_class_order))
        self._all_position = {
            class_id: index for index, class_id in enumerate(self.all_class_order)
        }
        self.register_buffer("all_text_tokens", all_text_tokens, persistent=True)
        self.register_buffer(
            "class_owner",
            torch.tensor([int(owner_map[c]) for c in range(self.num_classes)], dtype=torch.long),
            persistent=True,
        )
        self.clip.logit_scale.requires_grad_(False)
        with torch.no_grad():
            reference = F.normalize(self.clip.encode_text(self.all_text_tokens), dim=-1)
        self.register_buffer("reference_text_bank", reference.detach(), persistent=False)
        self.expert_branches = ("vision", "text")
        self.expert_bank: Any = None

    def owner_ids(self, labels: torch.Tensor) -> torch.Tensor:
        return self.class_owner.index_select(0, labels.long())

    def candidate_tokens(self, candidate_classes: Sequence[int]) -> torch.Tensor:
        positions = torch.tensor(
            [self._all_position[int(class_id)] for class_id in candidate_classes],
            dtype=torch.long,
            device=self.all_text_tokens.device,
        )
        return self.all_text_tokens.index_select(0, positions)

    def reference_text_for(self, candidate_classes: Sequence[int]) -> torch.Tensor:
        positions = torch.tensor(
            [self._all_position[int(class_id)] for class_id in candidate_classes],
            dtype=torch.long,
            device=self.reference_text_bank.device,
        )
        return self.reference_text_bank.index_select(0, positions)

    def _encode_image(self, images: torch.Tensor, expert_id: int | None) -> torch.Tensor:
        raise NotImplementedError

    def _encode_text(self, tokens: torch.Tensor, expert_id: int | None) -> torch.Tensor:
        raise NotImplementedError

    def features_for_expert(
        self, images: torch.Tensor, tokens: torch.Tensor, expert_id: int | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            F.normalize(self._encode_image(images, expert_id), dim=-1),
            F.normalize(self._encode_text(tokens, expert_id), dim=-1),
        )

    def logits_for_expert(
        self, images: torch.Tensor, tokens: torch.Tensor, expert_id: int | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image, text = self.features_for_expert(images, tokens, expert_id)
        return self.clip.logit_scale.exp() * image @ text.t(), image, text

    @torch.no_grad()
    def prepare_owner_group_clip_pair(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        candidate_classes: Sequence[int],
    ) -> dict[str, Any]:
        owners = self.owner_ids(labels)
        present = sorted(int(value) for value in owners.unique().tolist())
        tokens = self.candidate_tokens(candidate_classes)
        local_labels = labels_to_candidate_positions(labels, candidate_classes)
        candidate_ids = torch.tensor(candidate_classes, dtype=torch.long, device=labels.device)
        candidate_owner = self.class_owner.index_select(0, candidate_ids)
        feature_dim = int(self.reference_text_bank.shape[1])
        routed_image = images.new_zeros((images.shape[0], feature_dim))
        routed_text = images.new_zeros((len(candidate_classes), feature_dim))
        image_indices: Dict[int, torch.Tensor] = {}
        for expert_id in present:
            indices = torch.nonzero(owners == expert_id, as_tuple=False).flatten()
            image_indices[expert_id] = indices
            image = F.normalize(
                self._encode_image(images.index_select(0, indices), expert_id), dim=-1
            )
            text = F.normalize(self._encode_text(tokens, expert_id), dim=-1)
            routed_image.index_copy_(0, indices, image)
            text_rows = torch.nonzero(candidate_owner == expert_id, as_tuple=False).flatten()
            if text_rows.numel():
                routed_text.index_copy_(0, text_rows, text.index_select(0, text_rows))
        return {
            "images": images,
            "tokens": tokens,
            "local_labels": local_labels,
            "candidate_owner": candidate_owner,
            "present": present,
            "image_indices": image_indices,
            "routed_image_detached": routed_image.detach(),
            "routed_text_detached": routed_text.detach(),
        }

    def prepared_owner_group_clip_pair_loss(
        self, prepared: Mapping[str, Any], expert_id: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        expert_id = int(expert_id)
        if expert_id not in prepared["present"]:
            raise ValueError(f"expert {expert_id} has no anchors in this minibatch")
        indices = prepared["image_indices"][expert_id]
        image_live = F.normalize(
            self._encode_image(prepared["images"].index_select(0, indices), expert_id),
            dim=-1,
        )
        image = prepared["routed_image_detached"].index_copy(0, indices, image_live)
        text_live = F.normalize(self._encode_text(prepared["tokens"], expert_id), dim=-1)
        text_rows = torch.nonzero(
            prepared["candidate_owner"] == expert_id, as_tuple=False
        ).flatten()
        text = prepared["routed_text_detached"]
        if text_rows.numel():
            text = text.index_copy(0, text_rows, text_live.index_select(0, text_rows))
        class_logits = self.clip.logit_scale.exp() * image @ text.t()
        pair_logits = class_logits.index_select(1, prepared["local_labels"])
        return clip_pair_loss_from_pair_logits(pair_logits, anchor_indices=indices), indices

    def oracle_logits(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        candidate_classes: Sequence[int],
    ) -> tuple[torch.Tensor, torch.Tensor, Dict[int, torch.Tensor]]:
        tokens = self.candidate_tokens(candidate_classes)
        owners = self.owner_ids(labels)
        logits_out = images.new_zeros((images.shape[0], len(candidate_classes)))
        image_out: torch.Tensor | None = None
        text_banks: Dict[int, torch.Tensor] = {}
        for expert_id in sorted(int(value) for value in owners.unique().tolist()):
            indices = torch.nonzero(owners == expert_id, as_tuple=False).flatten()
            logits, image, text = self.logits_for_expert(
                images.index_select(0, indices), tokens, expert_id
            )
            if image_out is None:
                image_out = images.new_zeros((images.shape[0], image.shape[1]))
            logits_out.index_copy_(0, indices, logits)
            image_out.index_copy_(0, indices, image)
            text_banks[expert_id] = text
        if image_out is None:
            raise ValueError("oracle_logits requires a non-empty batch")
        return logits_out, image_out, text_banks
