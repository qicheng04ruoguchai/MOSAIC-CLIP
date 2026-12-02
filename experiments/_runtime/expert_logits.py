"""Expert-logit extraction used by the released cache builder."""

from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.inference_mode()
def all_expert_logits(model, images: torch.Tensor, candidates: list[int]) -> torch.Tensor:
    """Evaluate every frozen expert without changing the recorded algorithm."""

    tokens = model.candidate_tokens(candidates)
    scale = model.clip.logit_scale.detach().exp()
    parts = []
    for expert_id in range(model.num_experts):
        image = F.normalize(model._encode_image(images, expert_id).float(), dim=-1)
        text = F.normalize(model._encode_text(tokens, expert_id).float(), dim=-1)
        parts.append(scale * image @ text.t())
    return torch.stack(parts, dim=1)
