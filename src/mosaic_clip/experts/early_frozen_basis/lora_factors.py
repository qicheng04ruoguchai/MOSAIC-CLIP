"""LoRA factor containers used by the confirmed M1 shared-basis bank."""

from __future__ import annotations

import base64
from collections import OrderedDict
from typing import Iterable, Mapping

import torch
from torch import nn


def _safe_key(name: str) -> str:
    return base64.urlsafe_b64encode(name.encode("utf-8")).decode("ascii").rstrip("=")


def lora_branch(name: str) -> str:
    return "vision" if name.startswith("visual.") else "text"


class LoRAFactorSet(nn.Module):
    """One named LoRA factor set with checkpoint-stable parameter keys."""

    def __init__(self, initial: Mapping[str, torch.Tensor]) -> None:
        super().__init__()
        self._original_names: OrderedDict[str, str] = OrderedDict()
        parameters: dict[str, nn.Parameter] = {}
        for name, tensor in initial.items():
            key = _safe_key(str(name))
            self._original_names[key] = str(name)
            parameters[key] = nn.Parameter(tensor.detach().clone())
        self.params = nn.ParameterDict(parameters)

    def named_lora_parameters(self) -> Iterable[tuple[str, nn.Parameter]]:
        for key, name in self._original_names.items():
            yield name, self.params[key]

    def overrides(self, prefix: str = "clip.") -> dict[str, nn.Parameter]:
        return {
            f"{prefix}{name}": self.params[key]
            for key, name in self._original_names.items()
        }
