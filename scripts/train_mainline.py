#!/usr/bin/env python3
"""Train the frozen MOSAIC-CLIP mainline without accessing Official TEST."""
from __future__ import annotations

import _bootstrap  # noqa: F401
from experiments.dispatch import dispatch

COMMANDS = {
    "pipeline": (
        "experiments._runtime.mainline_training",
        "run owner assignment, expert training, VAL cache, and Router training",
    ),
    "experts": (
        "experiments.mainline.expert_training",
        "train the causal owner assignment and paired EFB expert bank",
    ),
    "development-cache": (
        "experiments.mainline.development_cache",
        "build FIT/VAL development caches only",
    ),
    "development-memory": (
        "experiments.mainline.development_memory",
        "build immutable frozen-CLIP FIT/VAL primitives without Official TEST",
    ),
    "router": (
        "experiments._runtime.router_training",
        "train and select the cache-FVS Router on development data",
    ),
    "imagenetr-static-features": (
        "experiments.mainline.imagenetr_static_features",
        "build ImageNet-R development-only static features",
    ),
}

if __name__ == "__main__":
    dispatch(COMMANDS, program="train_mainline")
