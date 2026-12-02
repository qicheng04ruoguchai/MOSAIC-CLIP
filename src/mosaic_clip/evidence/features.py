"""Small feature primitives shared by release training and evaluation."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class FitFeatureNormalizer:
    """Column normalizer fitted only on causally legal FIT observations."""

    FORMAT = "mosaic_clip_v2_fit_normalizer_v1"

    def __init__(self, eps: float = 1e-5) -> None:
        self.eps = float(eps)
        self.mean: Tensor | None = None
        self.std: Tensor | None = None
        self.count: Tensor | None = None

    def transform(self, values: Tensor, valid_mask: Tensor | None = None) -> Tensor:
        if self.mean is None or self.std is None:
            raise RuntimeError("normalizer must be fitted or loaded before transform")
        mean = self.mean.to(device=values.device, dtype=torch.float32)
        std = self.std.to(device=values.device, dtype=torch.float32)
        if values.shape[-1] != len(mean):
            raise ValueError("normalizer input dimension mismatch")
        result = (values.float() - mean) / std
        if valid_mask is not None:
            if valid_mask.shape != values.shape:
                raise ValueError("normalizer valid-mask shape mismatch")
            result = result.masked_fill(~valid_mask.bool(), 0.0)
        return result

    def state_dict(self) -> dict[str, Any]:
        if self.mean is None or self.std is None or self.count is None:
            raise RuntimeError("cannot serialize an unfitted normalizer")
        return {
            "format": self.FORMAT,
            "eps": self.eps,
            "mean": self.mean.detach().cpu(),
            "std": self.std.detach().cpu(),
            "count": self.count.detach().cpu(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("format") != self.FORMAT:
            raise ValueError("unsupported release feature-normalizer state")
        self.eps = float(state["eps"])
        self.mean = state["mean"].detach().float().clone()
        self.std = state["std"].detach().float().clone()
        self.count = state["count"].detach().long().clone()


def causal_feature_normalizer(values: Tensor, valid: Tensor) -> FitFeatureNormalizer:
    """Fit the cumulative FIT-only normalizer, using identity for future columns."""

    x = values.float()
    mask = valid.bool()
    if x.ndim != 2 or mask.shape != x.shape or not len(x):
        raise ValueError("normalizer expects non-empty aligned [N,D] values and mask")
    count = mask.sum(0)
    denominator = count.clamp_min(1).to(x.dtype)
    weights = mask.to(x.dtype)
    mean = (x * weights).sum(0) / denominator
    centered = torch.where(mask, x - mean, torch.zeros_like(x))
    std = (centered.square().sum(0) / denominator).sqrt().clamp_min(1e-5)
    empty = count.eq(0)
    mean = mean.masked_fill(empty, 0.0)
    std = std.masked_fill(empty, 1.0)
    normalizer = FitFeatureNormalizer()
    normalizer.load_state_dict({
        "format": FitFeatureNormalizer.FORMAT,
        "eps": 1e-5,
        "mean": mean.detach().cpu(),
        "std": std.detach().cpu(),
        "count": count.detach().cpu(),
    })
    return normalizer


class VisualPrototypeBank:
    """FIT-only normalized image prototypes in fixed class-index order."""

    FORMAT = "mosaic_clip_visual_prototypes_v1"

    def __init__(self, class_order: Sequence[int]) -> None:
        self.class_order = tuple(int(value) for value in class_order)
        self.prototypes: Tensor | None = None
        self.fit_counts: Tensor | None = None

    def fit(self, embeddings: Tensor, labels: Tensor) -> "VisualPrototypeBank":
        x = F.normalize(embeddings.float(), dim=-1)
        labels = labels.long().to(x.device)
        prototypes: list[Tensor] = []
        counts: list[int] = []
        for class_id in self.class_order:
            rows = labels.eq(class_id)
            count = int(rows.sum())
            if count == 0:
                raise ValueError(f"FIT has no visual-prototype rows for class {class_id}")
            prototypes.append(F.normalize(x[rows].mean(0), dim=0))
            counts.append(count)
        self.prototypes = torch.stack(prototypes).detach().clone()
        self.fit_counts = torch.tensor(counts, dtype=torch.long)
        return self

    def state_dict(self) -> dict[str, Any]:
        if self.prototypes is None or self.fit_counts is None:
            raise RuntimeError("cannot serialize unfitted visual prototypes")
        return {
            "format": self.FORMAT,
            "class_order": list(self.class_order),
            "prototypes": self.prototypes.detach().cpu(),
            "fit_counts": self.fit_counts.detach().cpu(),
        }


class CLS12Capture:
    """Capture normalized block-12 CLS states from CLIP ViT-B/16."""

    def __init__(self, visual: nn.Module) -> None:
        blocks = visual.transformer.resblocks
        if len(blocks) < 12:
            raise ValueError("CLS12 capture requires a 12-block visual transformer")
        self.value: Tensor | None = None
        self.handle = blocks[11].register_forward_hook(self._capture)

    def _capture(self, _module: nn.Module, _args: tuple[Any, ...], output: Tensor) -> None:
        self.value = F.normalize(output[0].float(), dim=-1).detach()

    def pop(self) -> Tensor:
        if self.value is None:
            raise RuntimeError("block-12 CLS hook did not observe a forward")
        result = self.value
        self.value = None
        return result

    def close(self) -> None:
        self.handle.remove()

    def __enter__(self) -> "CLS12Capture":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()
