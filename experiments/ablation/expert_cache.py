#!/usr/bin/env python3
"""Inject an ablation model loader, then call the unchanged VAL cache builder."""
from __future__ import annotations

import argparse
import sys

from experiments.ablation.expert_variants import model_factory
from mosaic_clip.training import expert_training
from mosaic_clip.training.expert_training import source


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("E1", "E2", "E4", "E5"), required=True)
    parser.add_argument(
        "--builder",
        choices=("development", "official_test"),
        default="development",
    )
    args, remaining = parser.parse_known_args()
    source.EarlyFrozenBasisModel = model_factory(args.variant)
    if args.builder == "development":
        from experiments.mainline import development_cache as builder
    else:
        from experiments._runtime import official_test_cache as builder
    sys.argv = [sys.argv[0], *remaining]
    builder.main()


if __name__ == "__main__": main()
