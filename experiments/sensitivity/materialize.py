from __future__ import annotations

import argparse
import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml
from omegaconf import OmegaConf

from mosaic_clip.utils.artifacts import atomic_json_dump, sha256_file, sha256_json

ROOT = Path(__file__).resolve().parents[2]
CORE_SEEDS = (0, 1, 2)


def load_registry() -> dict[str, Any]:
    return yaml.safe_load((ROOT / "configs/experiments.yaml").read_text(encoding="utf-8"))


def token(value: float | int) -> str:
    return str(value).replace("-", "m").replace(".", "p")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("cifar100", "imagenet-r"), required=True)
    parser.add_argument(
        "--axis",
        choices=("num_experts", "text_lr_scale", "xmcd_alpha", "class_loss_weight"),
        required=True,
    )
    parser.add_argument("--value", type=float, required=True)
    parser.add_argument("--seed", type=int, choices=CORE_SEEDS, required=True)
    parser.add_argument("--output-root", default="runs/sensitivity/configs")
    args = parser.parse_args()

    registry = load_registry()
    grid = registry["sensitivity"]["grids"][args.dataset][args.axis]
    value: float | int = int(args.value) if args.axis == "num_experts" else float(args.value)
    if value not in grid:
        raise SystemExit(f"unregistered point {args.axis}={value}; allowed values: {grid}")

    config_path = ROOT / "configs/mainline" / f"{args.dataset}.yaml"
    router_path = ROOT / "configs/mainline" / f"{args.dataset}.router.json"
    cfg = OmegaConf.load(config_path)
    candidate = json.loads(router_path.read_text(encoding="utf-8"))
    cfg.seed = args.seed
    cfg.seeds = [args.seed]
    cfg.hpo_seeds = list(CORE_SEEDS)
    cfg.stage = "SUPPLEMENTAL_SENSITIVITY_VAL"
    cfg.trial_id = f"MOSAIC_CLIP_{args.dataset}_{args.axis}_{token(value)}_S{args.seed}"

    if args.axis == "num_experts":
        cfg.num_experts = value
        cfg.expert_capacity = int(math.ceil(int(cfg.num_classes) / value))
        cfg.router.owners = value
    elif args.axis == "text_lr_scale":
        cfg.text_lr_scale = value
    elif args.axis == "xmcd_alpha":
        cfg.xmcd_alpha = value
        cfg.partition_mixing_weight = value
    else:
        candidate["class_loss_weight"] = value

    candidate["candidate_id"] = cfg.trial_id + "_HARD_FVS"
    axes = deepcopy(candidate.get("tuning_axis_identity", {}))
    axes[args.axis] = value
    candidate["tuning_axis_identity"] = axes
    candidate["official_test_accessed"] = False
    candidate["resolved_config_hash"] = sha256_json(
        {key: candidate[key] for key in sorted(candidate) if key != "resolved_config_hash"}
    )

    output = (ROOT / args.output_root / args.dataset / args.axis / token(value) / f"seed_{args.seed}").resolve()
    output.mkdir(parents=True, exist_ok=True)
    variant_config = output / "upstream.yaml"
    OmegaConf.save(cfg, variant_config)
    variant_router = output / "router.json"
    atomic_json_dump(variant_router, candidate)
    freeze = {
        "format": "mosaic_clip_sensitivity_freeze_v1",
        "status": "CONFIG_FROZEN_BEFORE_TEST",
        "configuration_frozen_before_test": True,
        "dataset": args.dataset,
        "architecture": "vanilla",
        "seed": args.seed,
        "family": "sensitivity",
        "axis": args.axis,
        "value": value,
        "selection": "none; preregistered supplemental point",
        "candidate": candidate,
        "upstream_config": str(variant_config),
        "upstream_config_sha256": sha256_file(variant_config),
        "router_config": str(variant_router),
        "router_config_sha256": sha256_file(variant_router),
        "official_test_accessed": False,
        "test_used_for_selection": False,
        "supplemental_evaluation_seeds": list(CORE_SEEDS),
    }
    freeze["identity"] = sha256_json(freeze)
    atomic_json_dump(output / "freeze.json", freeze)
    print(json.dumps({"status": "MATERIALIZED", "output": str(output)}, sort_keys=True))


if __name__ == "__main__":
    main()
