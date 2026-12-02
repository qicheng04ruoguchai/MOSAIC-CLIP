#!/usr/bin/env python3
"""Materialize one registered partition ablation without Official TEST access."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from omegaconf import OmegaConf

from mosaic_clip.experts.owner_assignment.balanced_owner import (
    make_balanced_owner_map,
    save_owner_map,
)
from mosaic_clip.utils.artifacts import atomic_json_dump, sha256_file, sha256_json


ROOT = Path(__file__).resolve().parents[2]
CORE_SEEDS = (0, 1, 2)


def _session_owner(plan: list[list[int]], classes: int) -> dict[int, int]:
    owner: dict[int, int] = {}
    for session, values in enumerate(plan):
        for class_id in map(int, values):
            if class_id in owner:
                raise RuntimeError("SESS-Full requires disjoint session class blocks")
            owner[class_id] = session
    if set(owner) != set(range(classes)) or len(plan) != 10:
        raise RuntimeError("SESS-Full plan differs from ten complete class blocks")
    return owner


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("cifar100", "imagenet-r"), required=True)
    parser.add_argument("--variant", choices=("SIM", "RD", "SESS-Full", "Full"), required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--router", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--seed", type=int, choices=CORE_SEEDS, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError("partition materialization output is not empty")
    output.mkdir(parents=True, exist_ok=True)
    config_path = Path(args.config).resolve()
    router_path = Path(args.router).resolve()
    protocol_path = Path(args.protocol).resolve()
    cfg = OmegaConf.load(config_path)
    dataset_name = str(cfg.dataset).lower().replace("_", "-")
    if dataset_name != args.dataset:
        raise RuntimeError("partition config dataset differs")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    rows = [row for row in protocol["seed_protocols"] if int(row["seed"]) == args.seed]
    if len(rows) != 1:
        raise RuntimeError("runtime protocol lacks a unique requested seed")
    plan = [list(map(int, values)) for values in rows[0]["session_plan"]]
    classes = int(cfg.num_classes)
    external_owner = None
    if args.variant == "SIM":
        cfg.partition = "P2_crossmodal_route_only"
        cfg.partition_mixing_weight = 1.0
        cfg.xmcd_alpha = 1.0
    elif args.variant == "Full":
        cfg.partition = "P5_joint_lambda050"
        cfg.partition_mixing_weight = 0.25
        cfg.xmcd_alpha = 0.25
    else:
        cfg.partition = "P0_external_balanced"
        cfg.partition_mixing_weight = None
        if args.variant == "SESS-Full":
            cfg.num_experts = 10
            cfg.expert_capacity = classes // 10
            cfg.router.owners = 10
            external_owner = _session_owner(plan, classes)
        else:
            external_owner = make_balanced_owner_map(
                num_classes=classes,
                num_experts=int(cfg.num_experts),
                seed=args.seed,
            )
        owner_path = output / "external_owner_map.json"
        save_owner_map(
            owner_path,
            external_owner,
            seed=args.seed,
            num_classes=classes,
            num_experts=int(cfg.num_experts),
        )
        cfg.owner_map_source = str(owner_path)
    cfg.seed = args.seed
    cfg.seeds = [args.seed]
    cfg.hpo_seeds = list(CORE_SEEDS)
    cfg.stage = "SUPPLEMENTAL_PARTITION_VAL"
    cfg.trial_id = f"MOSAIC_CLIP_{args.dataset}_PARTITION_{args.variant}_S{args.seed}"
    cfg.artifacts.unified_protocol = str(protocol_path)

    resolved_config = output / "upstream.yaml"
    OmegaConf.save(cfg, resolved_config)
    router = json.loads(router_path.read_text(encoding="utf-8"))
    router["candidate_id"] = cfg.trial_id + "_HARD_FVS"
    router["official_test_accessed"] = False
    router["resolved_config_hash"] = sha256_json({
        key: router[key] for key in sorted(router) if key != "resolved_config_hash"
    })
    resolved_router = output / "router.json"
    atomic_json_dump(resolved_router, router)
    freeze = {
        "format": "mosaic_clip_partition_ablation_freeze_v1",
        "status": "CONFIG_FROZEN_BEFORE_TEST",
        "configuration_frozen_before_test": True,
        "family": "partition_ablation",
        "partition_variant": args.variant,
        "variant": "F0",
        "dataset": args.dataset,
        "architecture": "vanilla",
        "seed": args.seed,
        "supplemental_evaluation_seeds": list(CORE_SEEDS),
        "upstream_config": str(resolved_config),
        "upstream_config_sha256": sha256_file(resolved_config),
        "router_config": str(resolved_router),
        "router_config_sha256": sha256_file(resolved_router),
        "protocol_sha256": sha256_file(protocol_path),
        "external_owner_map_sha256": (
            sha256_file(output / "external_owner_map.json")
            if external_owner is not None else None
        ),
        "selection_split": "VAL",
        "official_test_accessed": False,
        "test_used_for_selection": False,
        "frozen_at": datetime.now(timezone.utc).isoformat(),
    }
    freeze["identity"] = sha256_json(freeze)
    atomic_json_dump(output / "freeze.json", freeze)
    atomic_json_dump(output / "manifest.json", {
        "status": "MATERIALIZED",
        "dataset": args.dataset,
        "variant": args.variant,
        "seed": args.seed,
        "config_sha256": sha256_file(resolved_config),
        "router_sha256": sha256_file(resolved_router),
        "freeze_sha256": sha256_file(output / "freeze.json"),
        "official_test_accessed": False,
    })
    print(json.dumps({"status": "MATERIALIZED", "output": str(output)}, sort_keys=True))


if __name__ == "__main__":
    main()
