"""Independent LoRA parameter banks over one shared frozen CLIP backbone."""

from __future__ import annotations

import base64
from collections import OrderedDict
from typing import Dict, Iterable, Mapping, Sequence

import torch
from torch import nn


def _safe_key(name: str) -> str:
    return base64.urlsafe_b64encode(name.encode("utf-8")).decode("ascii").rstrip("=")


def _is_lora_parameter(name: str) -> bool:
    return "lora_" in name and "lora_text_projection" not in name


def lora_branch(name: str) -> str:
    return "vision" if name.startswith("visual.") else "text"


class IndependentLoRAExpert(nn.Module):
    """A self-contained clone of the selected LoRA parameters."""

    def __init__(self, initial: Mapping[str, torch.Tensor]):
        super().__init__()
        self._original_names = OrderedDict()
        params = {}
        for name, tensor in initial.items():
            key = _safe_key(name)
            self._original_names[key] = name
            params[key] = nn.Parameter(tensor.detach().clone())
        self.params = nn.ParameterDict(params)

    def overrides(self, prefix: str = "clip.") -> Dict[str, nn.Parameter]:
        return {
            f"{prefix}{name}": self.params[key]
            for key, name in self._original_names.items()
        }

    def named_lora_parameters(self) -> Iterable[tuple[str, nn.Parameter]]:
        for key, name in self._original_names.items():
            yield name, self.params[key]

    def parameter_count(self, branch: str | None = None) -> int:
        return sum(
            int(param.numel())
            for name, param in self.named_lora_parameters()
            if branch is None or lora_branch(name) == branch
        )


class IndependentLoRAExpertBank(nn.Module):
    """Ten independent parameter sets; no sample-indexed state is retained."""

    def __init__(
        self,
        clip_model: nn.Module,
        num_experts: int,
        branches: Sequence[str],
    ):
        super().__init__()
        branch_set = {str(x) for x in branches}
        if not branch_set or not branch_set.issubset({"vision", "text"}):
            raise ValueError(f"invalid expert branches: {sorted(branch_set)}")

        selected = OrderedDict(
            (name, param)
            for name, param in clip_model.named_parameters()
            if _is_lora_parameter(name) and lora_branch(name) in branch_set
        )
        if not selected:
            raise ValueError("no LoRA parameters matched the requested branches")

        self.branches = tuple(sorted(branch_set))
        self.experts = nn.ModuleList(
            IndependentLoRAExpert(selected) for _ in range(int(num_experts))
        )
        for param in clip_model.parameters():
            param.requires_grad_(False)

    def __len__(self) -> int:
        return len(self.experts)

    def expert(self, expert_id: int) -> IndependentLoRAExpert:
        return self.experts[int(expert_id)]

    def overrides(self, expert_id: int, prefix: str = "clip.") -> Dict[str, nn.Parameter]:
        return self.expert(expert_id).overrides(prefix=prefix)

    def parameters_for(self, expert_id: int) -> list[nn.Parameter]:
        return list(self.expert(expert_id).parameters())

    def counts(self) -> Dict[str, int | list[int]]:
        per_expert = [expert.parameter_count() for expert in self.experts]
        return {
            "parameters_per_expert": per_expert,
            "total_trainable_parameters": int(sum(per_expert)),
            "vision_lora_parameters": int(
                sum(expert.parameter_count("vision") for expert in self.experts)
            ),
            "text_lora_parameters": int(
                sum(expert.parameter_count("text") for expert in self.experts)
            ),
            "logit_scale_parameters": 0,
        }


def select_base_lora_parameters(
    clip_model: nn.Module, branches: Sequence[str] = ("vision", "text")
) -> list[nn.Parameter]:
    branch_set = set(branches)
    selected = []
    for name, param in clip_model.named_parameters():
        trainable = _is_lora_parameter(name) and lora_branch(name) in branch_set
        param.requires_grad_(trainable)
        if trainable:
            selected.append(param)
    return selected
