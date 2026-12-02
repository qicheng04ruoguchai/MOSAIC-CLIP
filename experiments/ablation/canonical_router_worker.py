#!/usr/bin/env python3
"""VAL-only metadata wrapper around the frozen Stage-2 Router worker."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from experiments._runtime.router_training import run
from mosaic_clip.utils.artifacts import atomic_json_dump, sha256_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True)
    parser.add_argument("--dataset", choices=("cifar100", "imagenet-r"), required=True)
    parser.add_argument("--architecture", choices=("vanilla",), default="vanilla")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--owner-map", required=True)
    parser.add_argument("--memory-root", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--development-cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-sessions", type=int, default=10)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = run(args)
    if (
        result.get("status") != "PASSED"
        or result.get("evaluation_split") != "VAL"
        or result.get("official_test_accessed") is not False
        or int(result.get("session_count", 10)) != 10
    ):
        raise RuntimeError("canonical Router result failed formal EVAL validation")
    prior_identity = result.get("canonical_result_identity", result["result_identity"])
    result["format"] = "mosaic_ablation_canonical_router_eval_result_v1"
    result["variant"] = args.variant
    result["canonical_result_identity"] = prior_identity
    result["ablation_wrapper"] = {
        "semantic_change": False,
        "purpose": "attach frozen ablation variant/lineage metadata",
        "official_test_accessed": False,
    }
    result["result_identity"] = sha256_json({
        "canonical_result_identity": prior_identity,
        "variant": args.variant,
        "dataset": args.dataset,
        "seed": args.seed,
    })
    result["completed_at"] = datetime.now(timezone.utc).isoformat()
    atomic_json_dump(Path(args.output) / "result.json", result)
    print(json.dumps({
        "status": "PASSED", "dataset": args.dataset, "variant": args.variant,
        "seed": args.seed, "evaluation_split": "VAL", "official_test_accessed": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
