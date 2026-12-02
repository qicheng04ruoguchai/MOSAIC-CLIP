#!/usr/bin/env python3
"""Prepare CIFAR-100 or verify the fixed ImageNet-R protocol."""
from __future__ import annotations

import _bootstrap  # noqa: F401
from experiments.dispatch import dispatch

COMMANDS = {
    "cifar100": (
        "experiments.mainline.prepare_cifar100",
        "download or validate CIFAR-100 outside the repository",
    ),
    "verify-imagenetr": (
        "experiments.mainline.verify_imagenetr_split",
        "verify fixed ImageNet-R development and Official TEST lists",
    ),
}

if __name__ == "__main__":
    dispatch(COMMANDS, program="prepare_data")
