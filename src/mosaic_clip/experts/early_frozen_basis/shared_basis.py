"""Confirmed M1 Early-Frozen shared-A/local-B paired LoRA bank."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import math
from typing import Mapping

import torch
from torch import nn

from .lora_factors import LoRAFactorSet, lora_branch


def canonicalize_lora_factors(
    lora_a: torch.Tensor, lora_b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return SVD-equivalent ``A'=Vh`` and ``B'=B U diag(S)`` factors."""

    if lora_a.ndim != 2 or lora_b.ndim != 2:
        raise ValueError("LoRA factors must be matrices")
    if lora_b.shape[1] != lora_a.shape[0]:
        raise ValueError("LoRA B columns must equal A rows")
    if lora_a.device != lora_b.device:
        raise ValueError("LoRA factors must be on the same device")
    dtype_a, dtype_b = lora_a.dtype, lora_b.dtype
    device = lora_a.device
    a32 = lora_a.detach().float()
    b32 = lora_b.detach().float()
    svd_kwargs = {"driver": "gesvd"} if a32.is_cuda else {}
    u, singular, vh = torch.linalg.svd(a32, full_matrices=False, **svd_kwargs)
    canonical_a = vh
    canonical_b = (b32 @ u) * singular.unsqueeze(0)
    residual = b32 @ a32 - canonical_b @ canonical_a
    canonical_b = canonical_b + residual @ canonical_a.transpose(0, 1)
    return (
        canonical_a.to(device=device, dtype=dtype_a),
        canonical_b.to(device=device, dtype=dtype_b),
    )


def _is_lora(name: str) -> bool:
    return "lora_" in name and "lora_text_projection" not in name


def _factor_kind(name: str) -> str:
    if name.endswith("lora_A"):
        return "A"
    if name.endswith("lora_B"):
        return "B"
    raise ValueError(f"unrecognized LoRA factor name: {name}")


def _mate_name(name: str) -> str:
    return name[:-1] + ("B" if _factor_kind(name) == "A" else "A")


def canonicalize_named_lora(
    named: Mapping[str, torch.Tensor],
) -> tuple[OrderedDict[str, torch.Tensor], dict[str, float]]:
    source = OrderedDict((str(name), value) for name, value in named.items())
    result: OrderedDict[str, torch.Tensor] = OrderedDict()
    errors: dict[str, float] = {}
    visited: set[str] = set()
    for name, value in source.items():
        if name in visited or _factor_kind(name) != "A":
            continue
        b_name = _mate_name(name)
        if b_name not in source:
            raise KeyError(f"missing paired factor {b_name}")
        new_a, new_b = canonicalize_lora_factors(value, source[b_name])
        old_delta = source[b_name].detach().float() @ value.detach().float()
        new_delta = new_b.detach().float() @ new_a.detach().float()
        errors[name[:-1]] = float((old_delta - new_delta).abs().max())
        result[name] = new_a
        result[b_name] = new_b
        visited.update((name, b_name))
    missing = sorted(set(source) - visited)
    if missing:
        raise ValueError(f"non-paired LoRA factors: {missing}")
    return OrderedDict((name, result[name]) for name in source), errors


class FrozenSharedBasisBank(nn.Module):
    """Warm paired LoRA followed only by the confirmed M1 expansion."""

    def __init__(self, clip_model: nn.Module, num_experts: int = 10) -> None:
        super().__init__()
        initial = OrderedDict(
            (name, parameter)
            for name, parameter in clip_model.named_parameters()
            if _is_lora(name)
        )
        if not initial:
            raise ValueError("no CLIP LoRA factors found")
        self.num_experts = int(num_experts)
        self.factor_names = tuple(initial)
        self.warm: LoRAFactorSet | None = LoRAFactorSet(initial)
        self.shared_a: LoRAFactorSet | None = None
        self.experts = nn.ModuleList()
        self.transitioned = False
        self.canonicalization_errors: dict[str, float] = {}
        self.text_lr_scale = 1.0
        self.vision_learning_rate: float | None = None
        self.text_learning_rate: float | None = None
        self.text_lr_scale_explicit = False
        for parameter in clip_model.parameters():
            parameter.requires_grad_(False)

    @staticmethod
    def _named(module: LoRAFactorSet) -> OrderedDict[str, nn.Parameter]:
        return OrderedDict(module.named_lora_parameters())

    def warm_parameters(self) -> list[nn.Parameter]:
        if self.transitioned or self.warm is None:
            return []
        return [parameter for _name, parameter in self.warm.named_lora_parameters()]

    def configure_local_adaptation(
        self,
        *,
        vision_learning_rate: float,
        text_lr_scale: float = 1.0,
        explicit: bool = True,
    ) -> None:
        scale = float(text_lr_scale)
        if not math.isfinite(scale) or scale < 0.0:
            raise ValueError("text_lr_scale must be finite and non-negative")
        self.text_lr_scale = scale
        self.vision_learning_rate = float(vision_learning_rate)
        self.text_learning_rate = float(vision_learning_rate) * scale
        self.text_lr_scale_explicit = bool(explicit)
        if self.transitioned:
            self._apply_local_trainability()

    def _apply_local_trainability(self) -> None:
        for expert in self.experts:
            for name, parameter in expert.named_lora_parameters():
                trainable = (
                    lora_branch(name) == "vision"
                    or self.text_lr_scale > 0.0
                )
                parameter.requires_grad_(trainable)
                if not trainable:
                    parameter.grad = None

    def named_parameters_for(
        self, expert_id: int | None = None
    ) -> list[tuple[str, nn.Parameter]]:
        if not self.transitioned:
            if expert_id is not None or self.warm is None:
                raise ValueError("warm phase has no expert parameters")
            return list(self.warm.named_lora_parameters())
        if expert_id is None:
            raise ValueError("post-transition update requires expert_id")
        return [
            (name, parameter)
            for name, parameter in self.experts[int(expert_id)].named_lora_parameters()
            if parameter.requires_grad
        ]

    def optimizer_parameter_groups_for(self, expert_id: int) -> list[dict]:
        if not self.transitioned:
            raise ValueError("branch-specific optimizer groups require local experts")
        if self.vision_learning_rate is None or self.text_learning_rate is None:
            raise RuntimeError("local adaptation learning rates are not configured")
        named = self.named_parameters_for(expert_id)
        vision = [
            parameter for name, parameter in named if lora_branch(name) == "vision"
        ]
        text = [
            parameter for name, parameter in named if lora_branch(name) == "text"
        ]
        if not vision:
            raise RuntimeError("local expert has no trainable vision parameters")
        groups = [{
            "params": vision,
            "lr": self.vision_learning_rate,
            "adaptation_branch": "vision",
        }]
        if self.text_lr_scale > 0.0:
            if not text:
                raise RuntimeError("non-zero text_lr_scale has no trainable text parameters")
            groups.append({
                "params": text,
                "lr": self.text_learning_rate,
                "adaptation_branch": "text",
            })
        elif text:
            raise AssertionError("Vision-only adaptation exposed Text parameters")
        return groups

    def adaptation_metadata(self) -> dict:
        return {
            "text_lr_scale": float(self.text_lr_scale),
            "vision_learning_rate": self.vision_learning_rate,
            "text_learning_rate": self.text_learning_rate,
            "text_lr_scale_explicit": bool(self.text_lr_scale_explicit),
            "text_parameters_frozen": bool(self.text_lr_scale == 0.0),
            "optimizer_parameter_groups": (
                ["vision", "text"] if self.text_lr_scale > 0.0 else ["vision"]
            ),
        }

    def _expand(self, named: Mapping[str, torch.Tensor]) -> None:
        a_values = OrderedDict(
            (name, value) for name, value in named.items() if _factor_kind(name) == "A"
        )
        b_values = OrderedDict(
            (name, value) for name, value in named.items() if _factor_kind(name) == "B"
        )
        self.shared_a = LoRAFactorSet(a_values)
        for parameter in self.shared_a.parameters():
            parameter.requires_grad_(False)
            parameter.grad = None
        self.experts = nn.ModuleList(
            LoRAFactorSet(b_values) for _ in range(self.num_experts)
        )
        self.warm = None
        self.transitioned = True
        self._apply_local_trainability()

    def transition(self) -> dict[str, float]:
        if self.transitioned or self.warm is None:
            raise RuntimeError("early-frozen transition may occur exactly once")
        canonical, errors = canonicalize_named_lora(self._named(self.warm))
        self._expand(canonical)
        self.canonicalization_errors = dict(errors)
        return dict(errors)

    def expand_for_checkpoint_load(self) -> None:
        if self.transitioned or self.warm is None:
            raise RuntimeError("checkpoint structure may be expanded exactly once")
        named = OrderedDict(
            (name, value.detach().clone())
            for name, value in self._named(self.warm).items()
        )
        self._expand(named)

    def parameters_for(self, expert_id: int | None = None) -> list[nn.Parameter]:
        return [parameter for _name, parameter in self.named_parameters_for(expert_id)]

    def overrides(
        self, expert_id: int | None, prefix: str = "clip."
    ) -> dict[str, torch.Tensor]:
        if not self.transitioned:
            if expert_id is not None or self.warm is None:
                raise ValueError("warm phase does not select an expert")
            named = self._named(self.warm)
        else:
            if expert_id is None or self.shared_a is None:
                raise ValueError("post-transition forward requires expert_id")
            shared = self._named(self.shared_a)
            local_b = self._named(self.experts[int(expert_id)])
            named = OrderedDict(
                (name, shared[name] if _factor_kind(name) == "A" else local_b[name])
                for name in self.factor_names
            )
        return {f"{prefix}{name}": value for name, value in named.items()}

    def shared_basis_hash(self) -> str | None:
        if not self.transitioned or self.shared_a is None:
            return None
        digest = hashlib.sha256()
        for name, parameter in self.shared_a.named_lora_parameters():
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    def assert_shared_basis_frozen(self, expected_hash: str) -> None:
        if self.shared_basis_hash() != expected_hash:
            raise AssertionError("M1 shared A basis changed after transition")

    def counts(self) -> dict[str, int | list[int]]:
        if not self.transitioned:
            warm = sum(parameter.numel() for parameter in self.warm_parameters())
            return {
                "total_stored_parameters": int(warm),
                "trainable_parameters": int(warm),
                "active_inference_parameters": int(warm),
                "parameters_updated_per_step": int(warm),
                "optimizer_parameter_count": int(warm),
                "parameters_per_expert": [],
                "shared_basis_parameters": 0,
            }
        if self.shared_a is None:
            raise RuntimeError("transitioned M1 bank has no shared basis")
        per = [sum(p.numel() for p in self.parameters_for(k)) for k in range(self.num_experts)]
        shared = sum(parameter.numel() for parameter in self.shared_a.parameters())
        return {
            "total_stored_parameters": int(shared + sum(per)),
            "trainable_parameters": int(sum(per)),
            "active_inference_parameters": int(shared + per[0]),
            "parameters_updated_per_step": int(per[0]),
            "optimizer_parameter_count": int(sum(per)),
            "parameters_per_expert": [int(value) for value in per],
            "shared_basis_parameters": int(shared),
            "vision_parameters": int(sum(
                parameter.numel()
                for module in self.experts
                for name, parameter in module.named_lora_parameters()
                if lora_branch(name) == "vision"
            )),
            "text_parameters": int(sum(
                parameter.numel()
                for module in self.experts
                for name, parameter in module.named_lora_parameters()
                if lora_branch(name) == "text"
            )),
            "trainable_vision_parameters": int(sum(
                parameter.numel()
                for module in self.experts
                for name, parameter in module.named_lora_parameters()
                if lora_branch(name) == "vision" and parameter.requires_grad
            )),
            "trainable_text_parameters": int(sum(
                parameter.numel()
                for module in self.experts
                for name, parameter in module.named_lora_parameters()
                if lora_branch(name) == "text" and parameter.requires_grad
            )),
            "text_lr_scale": float(self.text_lr_scale),
        }


def optimizer_contains_parameter(
    optimizer: torch.optim.Optimizer, parameter: nn.Parameter
) -> bool:
    return any(parameter is item for group in optimizer.param_groups for item in group["params"])
