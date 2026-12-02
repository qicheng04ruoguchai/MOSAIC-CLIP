"""Protocol-aligned models and loss plumbing for MOSAIC-CLIP Experiment 1B.

The official path keeps the archived Seq LoRA exposed-class candidate order
and imports the canonical ``clip_pair`` callable from :mod:`main_gcl`.
Expert training uses the same full minibatch pair-negative pool.  Only the
active owner's image/text anchors carry gradients; other owners remain
detached negatives.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call

from mosaic_clip.models.clip.losses import (
    clip_contrastive_loss_from_logits,
    clip_pair_loss_from_pair_logits,
)

from mosaic_clip.experts.owner_assignment.expert_bank import IndependentLoRAExpertBank, select_base_lora_parameters


EXP1B_VARIANTS = {
    "seq_lora_original_protocol",
    "vision_only_experts_clip_pair",
    "text_only_experts_clip_pair",
    "paired_vision_text_experts_clip_pair",
}


def ordered_exposed_classes(
    session_plan: Sequence[Sequence[int]], session_id: int
) -> list[int]:
    """Match ``LoRAMethod.current_class_names`` insertion order."""
    ordered: list[int] = []
    seen: set[int] = set()
    for sid in range(int(session_id) + 1):
        for class_id in session_plan[sid]:
            class_id = int(class_id)
            if class_id not in seen:
                ordered.append(class_id)
                seen.add(class_id)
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
    def __init__(self, clip_model: nn.Module):
        super().__init__()
        self.clip = clip_model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.clip.encode_image(images)


class _TextEncoder(nn.Module):
    def __init__(self, clip_model: nn.Module):
        super().__init__()
        self.clip = clip_model

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.clip.encode_text(tokens)


class ProtocolAlignedExpertModel(nn.Module):
    """One shared CLIP backbone with Seq LoRA or independent owner LoRAs."""

    def __init__(
        self,
        clip_model: nn.Module,
        all_text_tokens: torch.Tensor,
        all_class_order: Sequence[int],
        owner_map: Mapping[int, int],
        variant: str,
        num_experts: int = 10,
    ) -> None:
        super().__init__()
        if variant not in EXP1B_VARIANTS:
            raise ValueError(f"unknown Experiment 1B variant {variant!r}")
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
        self.variant = str(variant)
        self.num_experts = int(num_experts)
        self.num_classes = int(num_classes)
        self.all_class_order = tuple(int(x) for x in all_class_order)
        self._all_position = {class_id: i for i, class_id in enumerate(self.all_class_order)}
        self.register_buffer("all_text_tokens", all_text_tokens, persistent=True)
        owner = torch.tensor(
            [int(owner_map[class_id]) for class_id in range(self.num_classes)], dtype=torch.long
        )
        self.register_buffer("class_owner", owner, persistent=True)

        self.expert_bank: Optional[IndependentLoRAExpertBank]
        if self.variant == "seq_lora_original_protocol":
            self.expert_bank = None
            self._seq_parameters = select_base_lora_parameters(
                self.clip, branches=("vision", "text")
            )
            self.expert_branches = ("vision", "text")
        else:
            branches = {
                "vision_only_experts_clip_pair": ("vision",),
                "text_only_experts_clip_pair": ("text",),
                "paired_vision_text_experts_clip_pair": ("vision", "text"),
            }[self.variant]
            self.expert_bank = IndependentLoRAExpertBank(
                self.clip, num_experts=self.num_experts, branches=branches
            )
            self._seq_parameters = []
            self.expert_branches = tuple(branches)

        self.clip.logit_scale.requires_grad_(False)
        with torch.no_grad():
            reference = F.normalize(self.clip.encode_text(self.all_text_tokens), dim=-1)
        self.register_buffer("reference_text_bank", reference.detach(), persistent=False)

    @property
    def is_expert_variant(self) -> bool:
        return self.expert_bank is not None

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

    def trainable_parameters_for(self, expert_id: Optional[int] = None) -> list[nn.Parameter]:
        if self.expert_bank is None:
            if expert_id is not None:
                raise ValueError("Seq LoRA does not take expert_id")
            return list(self._seq_parameters)
        if expert_id is None:
            raise ValueError("expert_id is required for expert variants")
        # Preserve the base model's named-parameter order. ParameterDict's
        # registration order is key-sorted and is not suitable for K=1
        # optimizer/state parity with the original Seq LoRA path.
        return [
            parameter
            for _name, parameter in self.expert_bank.expert(int(expert_id)).named_lora_parameters()
        ]

    def named_trainable_state(self) -> OrderedDict[str, torch.Tensor]:
        if self.expert_bank is not None:
            return OrderedDict(self.expert_bank.state_dict())
        selected = {id(p) for p in self._seq_parameters}
        return OrderedDict(
            (name, tensor) for name, tensor in self.clip.named_parameters() if id(tensor) in selected
        )

    def _encode_image(self, images: torch.Tensor, expert_id: Optional[int]) -> torch.Tensor:
        if self.expert_bank is None or "vision" not in self.expert_branches:
            return self.clip.encode_image(images)
        return functional_call(
            _ImageEncoder(self.clip),
            self.expert_bank.overrides(int(expert_id), prefix="clip."),
            (images,),
            strict=False,
        )

    def _encode_text(self, tokens: torch.Tensor, expert_id: Optional[int]) -> torch.Tensor:
        if self.expert_bank is None or "text" not in self.expert_branches:
            return self.clip.encode_text(tokens)
        return functional_call(
            _TextEncoder(self.clip),
            self.expert_bank.overrides(int(expert_id), prefix="clip."),
            (tokens,),
            strict=False,
        )

    def features_for_expert(
        self, images: torch.Tensor, tokens: torch.Tensor, expert_id: Optional[int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        image_features = F.normalize(self._encode_image(images, expert_id), dim=-1)
        text_features = F.normalize(self._encode_text(tokens, expert_id), dim=-1)
        return image_features, text_features

    def logits_for_expert(
        self, images: torch.Tensor, tokens: torch.Tensor, expert_id: Optional[int]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image_features, text_features = self.features_for_expert(images, tokens, expert_id)
        logits = self.clip.logit_scale.exp() * image_features @ text_features.t()
        return logits, image_features, text_features

    def seq_clip_pair_loss(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        candidate_classes: Sequence[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.expert_bank is not None:
            raise RuntimeError("seq_clip_pair_loss is only valid for Seq LoRA")
        tokens = self.candidate_tokens(candidate_classes)
        local_labels = labels_to_candidate_positions(labels, candidate_classes)
        logits, image_features, text_features = self.logits_for_expert(images, tokens, None)
        loss = clip_contrastive_loss_from_logits(logits, local_labels)
        return loss, logits, image_features, text_features

    def owner_group_clip_pair_loss(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        candidate_classes: Sequence[int],
        expert_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Original pair loss with a full-B detached-negative pool for one owner."""
        if self.expert_bank is None:
            raise RuntimeError("owner_group_clip_pair_loss requires an expert bank")
        owners = self.owner_ids(labels)
        anchor_indices = torch.nonzero(
            owners == int(expert_id), as_tuple=False
        ).flatten()
        if int(anchor_indices.numel()) == 0:
            raise ValueError(f"expert {expert_id} has no owner samples in this batch")

        tokens = self.candidate_tokens(candidate_classes)
        local_labels = labels_to_candidate_positions(labels, candidate_classes)
        image_live, text_live = self.features_for_expert(images, tokens, int(expert_id))

        if "vision" in self.expert_branches:
            live_rows = (owners == int(expert_id)).unsqueeze(1)
            image_features = torch.where(live_rows, image_live, image_live.detach())
        else:
            image_features = image_live

        if "text" in self.expert_branches:
            candidate_owner = self.class_owner.index_select(
                0,
                torch.tensor(candidate_classes, dtype=torch.long, device=labels.device),
            )
            live_text = (candidate_owner == int(expert_id)).unsqueeze(1)
            text_features = torch.where(live_text, text_live, text_live.detach())
        else:
            text_features = text_live

        class_logits = self.clip.logit_scale.exp() * image_features @ text_features.t()
        pair_logits = class_logits.index_select(1, local_labels)
        loss = clip_pair_loss_from_pair_logits(pair_logits, anchor_indices=anchor_indices)
        return loss, class_logits, image_features, text_features, anchor_indices

    def owner_group_clip_pair_losses(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        candidate_classes: Sequence[int],
    ) -> Dict[int, tuple[torch.Tensor, torch.Tensor]]:
        """Compatibility wrapper returning every owner loss.

        The formal runner uses :meth:`prepare_owner_group_clip_pair` followed
        by one :meth:`prepared_owner_group_clip_pair_loss`/backward/step at a time so it
        never retains all expert autograd graphs concurrently.
        """
        prepared = self.prepare_owner_group_clip_pair(
            images, labels, candidate_classes
        )
        return {
            expert_id: self.prepared_owner_group_clip_pair_loss(prepared, expert_id)
            for expert_id in prepared["present"]
        }

    @torch.no_grad()
    def prepare_owner_group_clip_pair(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        candidate_classes: Sequence[int],
    ) -> dict:
        """Create the full routed negative bank without retaining a graph."""
        if self.expert_bank is None:
            raise RuntimeError("owner-group clip_pair requires an expert bank")
        owners = self.owner_ids(labels)
        present = sorted(int(x) for x in owners.unique().tolist())
        tokens = self.candidate_tokens(candidate_classes)
        local_labels = labels_to_candidate_positions(labels, candidate_classes)
        candidate_ids = torch.tensor(
            candidate_classes, dtype=torch.long, device=labels.device
        )
        candidate_owner = self.class_owner.index_select(0, candidate_ids)

        image_indices: Dict[int, torch.Tensor] = {}
        feature_dim = int(self.reference_text_bank.shape[1])
        routed_image_detached = images.new_zeros((images.shape[0], feature_dim))
        routed_text_detached = images.new_zeros((len(candidate_classes), feature_dim))
        for expert_id in present:
            indices = torch.nonzero(owners == expert_id, as_tuple=False).flatten()
            image_indices[expert_id] = indices
            image_features = F.normalize(
                self._encode_image(images.index_select(0, indices), expert_id), dim=-1
            )
            text_features = F.normalize(self._encode_text(tokens, expert_id), dim=-1)
            routed_image_detached = routed_image_detached.index_copy(
                0, indices, image_features
            )
            text_rows = torch.nonzero(
                candidate_owner == expert_id, as_tuple=False
            ).flatten()
            if int(text_rows.numel()) > 0:
                routed_text_detached = routed_text_detached.index_copy(
                    0, text_rows, text_features.index_select(0, text_rows)
                )

        return {
            "images": images,
            "tokens": tokens,
            "local_labels": local_labels,
            "candidate_owner": candidate_owner,
            "present": present,
            "image_indices": image_indices,
            "routed_image_detached": routed_image_detached.detach(),
            "routed_text_detached": routed_text_detached.detach(),
        }

    def prepared_owner_group_clip_pair_loss(
        self, prepared: dict, expert_id: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build one active owner's graph against the full detached B-way pool."""
        expert_id = int(expert_id)
        if expert_id not in prepared["present"]:
            raise ValueError(f"expert {expert_id} has no anchors in this minibatch")
        indices = prepared["image_indices"][expert_id]
        image_features = prepared["routed_image_detached"]
        if "vision" in self.expert_branches:
            image_live = F.normalize(
                self._encode_image(
                    prepared["images"].index_select(0, indices), expert_id
                ),
                dim=-1,
            )
            image_features = image_features.index_copy(0, indices, image_live)

        text_features = prepared["routed_text_detached"]
        if "text" in self.expert_branches:
            text_live = F.normalize(
                self._encode_text(prepared["tokens"], expert_id), dim=-1
            )
            text_rows = torch.nonzero(
                prepared["candidate_owner"] == expert_id, as_tuple=False
            ).flatten()
            if int(text_rows.numel()) > 0:
                text_features = text_features.index_copy(
                    0, text_rows, text_live.index_select(0, text_rows)
                )

        class_logits = self.clip.logit_scale.exp() * image_features @ text_features.t()
        pair_logits = class_logits.index_select(1, prepared["local_labels"])
        loss = clip_pair_loss_from_pair_logits(pair_logits, anchor_indices=indices)
        return loss, indices

    def oracle_logits(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        candidate_classes: Sequence[int],
    ) -> tuple[torch.Tensor, torch.Tensor, Dict[int, torch.Tensor]]:
        tokens = self.candidate_tokens(candidate_classes)
        if self.expert_bank is None:
            logits, images_out, text = self.logits_for_expert(images, tokens, None)
            return logits, images_out, {0: text}

        owners = self.owner_ids(labels)
        logits_out = images.new_zeros((images.shape[0], len(candidate_classes)))
        image_out: Optional[torch.Tensor] = None
        text_banks: Dict[int, torch.Tensor] = {}
        for expert_id in sorted(int(x) for x in owners.unique().tolist()):
            indices = torch.nonzero(owners == expert_id, as_tuple=False).flatten()
            logits, image_features, text_features = self.logits_for_expert(
                images.index_select(0, indices), tokens, expert_id
            )
            if image_out is None:
                image_out = images.new_zeros((images.shape[0], image_features.shape[1]))
            logits_out = logits_out.index_copy(0, indices, logits)
            image_out = image_out.index_copy(0, indices, image_features)
            text_banks[expert_id] = text_features
        assert image_out is not None
        return logits_out, image_out, text_banks

    def parameter_counts(self) -> Dict[str, int | list[int]]:
        if self.expert_bank is not None:
            counts = self.expert_bank.counts()
        else:
            vision = 0
            text = 0
            selected = {id(p) for p in self._seq_parameters}
            for name, param in self.clip.named_parameters():
                if id(param) not in selected:
                    continue
                if name.startswith("visual."):
                    vision += int(param.numel())
                else:
                    text += int(param.numel())
            counts = {
                "parameters_per_expert": [vision + text],
                "total_trainable_parameters": vision + text,
                "vision_lora_parameters": vision,
                "text_lora_parameters": text,
            }
        counts["logit_scale_parameters"] = 0
        counts["total_model_parameters"] = int(sum(p.numel() for p in self.parameters()))
        return counts
