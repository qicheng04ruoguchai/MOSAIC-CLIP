"""Canonical symmetric CLIP pair loss used by the Seq LoRA GCL baseline."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def clip_pair_loss_from_pair_logits(
    pair_logits: torch.Tensor,
    anchor_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply symmetric image/text CE to a square sample-pair logit matrix."""
    if pair_logits.ndim != 2 or pair_logits.shape[0] != pair_logits.shape[1]:
        raise ValueError(
            f"Expected square 2D pair logits [B,B], got shape={tuple(pair_logits.shape)}"
        )
    batch_size = int(pair_logits.shape[0])
    if batch_size == 0:
        return pair_logits.sum() * 0.0
    targets = torch.arange(batch_size, device=pair_logits.device)
    if anchor_indices is None:
        anchor_indices = targets
    else:
        anchor_indices = anchor_indices.to(device=pair_logits.device, dtype=torch.long)
        if anchor_indices.ndim != 1 or int(anchor_indices.numel()) == 0:
            raise ValueError("anchor_indices must be a non-empty 1D tensor")
    anchor_targets = targets.index_select(0, anchor_indices)
    loss_i2t = F.cross_entropy(pair_logits.index_select(0, anchor_indices), anchor_targets)
    loss_t2i = F.cross_entropy(pair_logits.t().index_select(0, anchor_indices), anchor_targets)
    return 0.5 * (loss_i2t + loss_t2i)


def clip_contrastive_loss_from_logits(
    logits: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    """Seq LoRA ``clip_pair`` callable.

    ``logits`` are ``[B, C_exposed]`` and ``labels`` are local exposed-class
    indices. Duplicate class labels intentionally create duplicate columns in
    the resulting ``[B, B]`` matrix.
    """
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits [B,C], got shape={tuple(logits.shape)}")
    if labels.ndim != 1:
        raise ValueError(f"Expected 1D labels [B], got shape={tuple(labels.shape)}")
    if logits.size(0) == 0:
        return logits.sum() * 0.0
    pair_logits = logits[:, labels.long()]
    return clip_pair_loss_from_pair_logits(pair_logits)

