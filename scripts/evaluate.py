#!/usr/bin/env python3
"""Build gated Official TEST artifacts and run frozen evaluation."""
from __future__ import annotations

import _bootstrap  # noqa: F401
from experiments.dispatch import dispatch

COMMANDS = {
    "build-test-cache": (
        "experiments._runtime.official_test_cache",
        "build a session-matched expert-logit cache after freeze",
    ),
    "build-test-primitive": (
        "experiments._runtime.official_test_primitive",
        "build the frozen-CLIP Official TEST primitive after configuration freeze",
    ),
    "formal": (
        "experiments._runtime.formal_evaluation",
        "evaluate one frozen mainline or supplemental seed",
    ),
    "verify-imagenetr-split": (
        "experiments.mainline.verify_imagenetr_split",
        "verify the fixed ImageNet-R list identities",
    ),
}

if __name__ == "__main__":
    dispatch(COMMANDS, program="evaluate")
