#!/usr/bin/env python3
"""Freeze one preregistered Router ablation before any Official TEST access."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from experiments.ablation.router_variants import VARIANTS
from mosaic_clip.utils.artifacts import atomic_json_dump, sha256_file, sha256_json


SUPPLEMENTAL_SEEDS = [0, 1, 2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("cifar100", "imagenet-r"), required=True)
    parser.add_argument("--variant", choices=tuple(sorted(VARIANTS)), required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument(
        "--decision-mode",
        choices=("marginalization", "hard_class_mapping"),
        default="marginalization",
    )
    parser.add_argument("--hidden", type=int)
    parser.add_argument("--lambda-class", type=float)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    candidate_path = Path(args.candidate).resolve()
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    if candidate.get("official_test_accessed") is not False:
        raise RuntimeError("candidate is not TEST-blind")
    output = Path(args.output).resolve()
    payload = {
        "format": "mosaic_clip_ablation_freeze_v1",
        "status": "CONFIG_FROZEN_BEFORE_TEST",
        "configuration_frozen_before_test": True,
        "family": "ablation",
        "dataset": args.dataset,
        "architecture": "vanilla",
        "variant": args.variant,
        "decision_mode": args.decision_mode,
        "hidden": args.hidden,
        "lambda_class": args.lambda_class,
        "candidate": str(candidate_path),
        "candidate_sha256": sha256_file(candidate_path),
        "supplemental_evaluation_seeds": SUPPLEMENTAL_SEEDS,
        "selection_split": "VAL",
        "official_test_accessed": False,
        "test_used_for_selection": False,
        "frozen_at": datetime.now(timezone.utc).isoformat(),
    }
    payload["identity"] = sha256_json(payload)
    if output.exists():
        existing = json.loads(output.read_text(encoding="utf-8"))
        stable_keys = set(payload) - {"frozen_at", "identity"}
        if all(existing.get(key) == payload.get(key) for key in stable_keys):
            print(json.dumps({"status": "REUSED_IDENTICAL", "output": str(output)}))
            return
        raise RuntimeError("a different ablation freeze already exists; refusing overwrite")
    atomic_json_dump(output, payload)
    print(json.dumps({"status": "CONFIG_FROZEN_BEFORE_TEST", "output": str(output)}))


if __name__ == "__main__":
    main()
