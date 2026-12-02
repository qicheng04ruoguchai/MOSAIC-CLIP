"""Fixed random balanced class ownership for MOSAIC-CLIP Experiment 1.

This module deliberately has no dependency on any retired partition or Router.
The mapping is an oracle trainability diagnostic built from the known label
universe; it never observes stream samples.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, Mapping


def make_balanced_owner_map(
    num_classes: int = 100,
    num_experts: int = 10,
    seed: int = 0,
) -> Dict[int, int]:
    if num_classes <= 0 or num_experts <= 0:
        raise ValueError("num_classes and num_experts must be positive")
    if num_classes % num_experts != 0:
        raise ValueError("balanced ownership requires num_classes % num_experts == 0")

    class_ids = list(range(num_classes))
    random.Random(int(seed)).shuffle(class_ids)
    classes_per_expert = num_classes // num_experts
    owner = {
        class_id: position // classes_per_expert
        for position, class_id in enumerate(class_ids)
    }
    validate_owner_map(owner, num_classes=num_classes, num_experts=num_experts)
    return owner


def validate_owner_map(
    owner_map: Mapping[int, int],
    num_classes: int = 100,
    num_experts: int = 10,
) -> None:
    normalized = {int(k): int(v) for k, v in owner_map.items()}
    expected = set(range(num_classes))
    if set(normalized) != expected:
        missing = sorted(expected - set(normalized))
        extra = sorted(set(normalized) - expected)
        raise ValueError(f"owner map label mismatch: missing={missing}, extra={extra}")
    counts = [0] * num_experts
    for class_id, expert_id in normalized.items():
        if not 0 <= expert_id < num_experts:
            raise ValueError(f"class {class_id} has invalid expert {expert_id}")
        counts[expert_id] += 1
    expected_count = num_classes // num_experts
    if counts != [expected_count] * num_experts:
        raise ValueError(f"unbalanced owner map: counts={counts}")


def save_owner_map(
    path: str | Path,
    owner_map: Mapping[int, int],
    *,
    seed: int,
    num_classes: int = 100,
    num_experts: int = 10,
) -> None:
    validate_owner_map(owner_map, num_classes=num_classes, num_experts=num_experts)
    payload = {
        "diagnostic": "oracle trainability diagnostic; not deployable routing",
        "seed": int(seed),
        "num_classes": int(num_classes),
        "num_experts": int(num_experts),
        "classes_per_expert": int(num_classes // num_experts),
        "class_to_owner": {str(k): int(v) for k, v in sorted(owner_map.items())},
    }
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_owner_map(path: str | Path) -> Dict[int, int]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = payload.get("class_to_owner", payload)
    owner = {int(k): int(v) for k, v in raw.items()}
    validate_owner_map(
        owner,
        num_classes=int(payload.get("num_classes", len(owner))),
        num_experts=int(payload.get("num_experts", len(set(owner.values())))),
    )
    return owner
