"""Sample-causal maturity trigger and transition invariants for Experiment 3B."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch


@dataclass
class MaturityFreezeTrigger:
    maturity_samples: int = 5
    freeze_mature_classes: int = 20
    triggered: bool = False
    freeze_sample_index: int | None = None
    freeze_exposed_classes: list[int] = field(default_factory=list)
    freeze_mature_class_ids: list[int] = field(default_factory=list)

    def check_after_observation(
        self,
        class_counts: torch.Tensor,
        sample_index: int,
        exposed_classes: Sequence[int],
    ) -> bool:
        """Return True exactly once, after the current count update."""
        if self.triggered:
            return False
        exposed = [int(x) for x in exposed_classes]
        mature = [c for c in exposed if int(class_counts[c]) >= self.maturity_samples]
        if len(mature) < self.freeze_mature_classes:
            return False
        self.triggered = True
        self.freeze_sample_index = int(sample_index)
        self.freeze_exposed_classes = exposed
        self.freeze_mature_class_ids = mature
        return True

    def state_dict(self) -> dict:
        return {
            "maturity_samples": int(self.maturity_samples),
            "freeze_mature_classes": int(self.freeze_mature_classes),
            "triggered": bool(self.triggered),
            "freeze_sample_index": self.freeze_sample_index,
            "freeze_exposed_classes": list(self.freeze_exposed_classes),
            "freeze_mature_classes_ids": list(self.freeze_mature_class_ids),
        }

    def load_state_dict(self, state: dict) -> None:
        self.maturity_samples = int(state["maturity_samples"])
        self.freeze_mature_classes = int(state["freeze_mature_classes"])
        self.triggered = bool(state["triggered"])
        self.freeze_sample_index = state["freeze_sample_index"]
        self.freeze_exposed_classes = [int(x) for x in state["freeze_exposed_classes"]]
        self.freeze_mature_class_ids = [int(x) for x in state["freeze_mature_classes_ids"]]


def assert_no_sample_level_state(payload) -> bool:
    forbidden = {
        "features", "feature_cache", "logits", "logit_cache", "gradients",
        "attention", "predictions", "sample_ids", "routing_trace", "replay",
        "sample_records", "all_expert_outputs",
    }
    stack = [payload]
    while stack:
        value = stack.pop()
        if isinstance(value, dict):
            for key, item in value.items():
                if str(key).lower() in forbidden:
                    raise AssertionError(f"forbidden sample-level state: {key}")
                stack.append(item)
        elif isinstance(value, (list, tuple)):
            stack.extend(value)
    return True

