"""Causal class exposure helpers.

Source: ``continual_clip/methods/mosaic_clip/model_core.py`` lines 11-23.
"""

from typing import Sequence


def ordered_exposed_classes(session_plan: Sequence[Sequence[int]], session_id: int) -> list[int]:
    ordered: list[int] = []
    seen: set[int] = set()
    for sid in range(int(session_id) + 1):
        for class_id in session_plan[sid]:
            value = int(class_id)
            if value not in seen:
                ordered.append(value)
                seen.add(value)
    return ordered

