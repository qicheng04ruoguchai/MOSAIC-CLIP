#!/usr/bin/env python3
"""Replay D0--D4 on one frozen Stage-2 A0 EVAL seed.

The worker consumes A0 Router checkpoints and the validated VAL all-expert
logit cache.  It performs no Router/expert training and never opens TEST data.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from experiments.ablation.decision_variants import DECISIONS, evaluate_decision
from experiments._runtime.evaluation import aggregate
from experiments._runtime.router_training import (
    load_protocol,
    owner_values,
    session_data,
    text_prototypes,
)
from mosaic_clip.routing.class_marginal_router.model import (
    deployment_outputs,
    load_frozen_router,
)
from mosaic_clip.training.expert_training.trainer import require_cuda
from mosaic_clip.utils.artifacts import atomic_json_dump, atomic_torch_save, sha256_file, sha256_json

ROOT = Path(__file__).resolve().parents[2]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def matching_seed(anchor: dict[str, Any], seed: int) -> dict[str, Any]:
    rows = [row for row in anchor["seeds"] if int(row["seed"]) == int(seed)]
    if len(rows) != 1:
        raise RuntimeError(f"anchor has no unique seed {seed}")
    return rows[0]


def assert_normalizer_identity(current, frozen: dict[str, Any]) -> None:
    state = current.state_dict()
    for key in ("mean", "std", "count"):
        if not torch.equal(state[key].cpu(), frozen[key].cpu()):
            raise RuntimeError(f"A0 normalizer replay mismatch: {key}")


def run(args: argparse.Namespace) -> dict[str, Any]:
    anchor_path = Path(args.anchor).resolve()
    anchor = json.loads(anchor_path.read_text())
    if anchor["dataset"] != args.dataset:
        raise RuntimeError("dataset differs from frozen anchor")
    if anchor["selection"]["official_test_accessed"] is not False:
        raise RuntimeError("anchor is not TEST-blind")
    seed_row = matching_seed(anchor, args.seed)
    owner_path = Path(seed_row["owner_map"]["path"])
    if sha256_file(owner_path) != seed_row["owner_map"]["sha256"]:
        raise RuntimeError("owner map differs from anchor manifest")
    protocol_path = Path(args.protocol).resolve()
    protocol = load_protocol(protocol_path, args.seed)
    plan = [list(map(int, row)) for row in protocol["session_plan"]]
    classes = max(value for row in plan for value in row) + 1
    owner_map = owner_values(owner_path, classes)
    memory_root = Path(seed_row["feature_cache"]["memory_root"])
    development_root = Path(seed_row["feature_cache"]["development_cache"])
    text_path = Path(seed_row["feature_cache"]["text_prototypes"])
    text = text_prototypes(text_path, classes)
    router_root = Path(seed_row["router"]["session_checkpoints_root"])
    output_root = Path(args.output_root).resolve() / args.dataset
    device = require_cuda(args.device)
    started = time.time()
    torch.cuda.reset_peak_memory_stats(device)
    per_variant: dict[str, dict[str, list[Any]]] = {
        variant: {"predictions": [], "metrics": [], "sessions": []}
        for variant in args.variants
    }
    for session in range(1, 11):
        data = session_data(
            memory_root=memory_root,
            development_root=development_root,
            text=text,
            owner_map=owner_map,
            plan=plan,
            session=session,
            seed=args.seed,
            device=device,
        )
        checkpoint_path = router_root / f"session_{session:02d}/checkpoint.pt"
        model, checkpoint = load_frozen_router(checkpoint_path, device=device)
        if checkpoint.get("official_test_accessed") is not False:
            raise RuntimeError("A0 checkpoint is not TEST-blind")
        if checkpoint["owner_map_sha256"] != seed_row["owner_map"]["sha256"]:
            raise RuntimeError("A0 checkpoint owner-map binding differs")
        assert_normalizer_identity(data["normalizer"], checkpoint["normalizer"])
        val_rows = torch.nonzero(data["val"], as_tuple=False).flatten()
        value = data["value"].index_select(0, val_rows)
        with torch.inference_mode():
            deployed = deployment_outputs(
                model,
                value,
                data["exposure"],
                data["mapping"],
                owners=max(owner_map) + 1,
            )
        production_hard = None
        if "D1" in args.variants:
            with torch.inference_mode():
                production_hard = deployment_outputs(
                    model,
                    value,
                    data["exposure"],
                    data["mapping"],
                    owners=max(owner_map) + 1,
                    decision_mode="hard_class_mapping",
                )
        cache = data["eval_cache"]
        labels = cache["label"].long().to(device)
        all_logits = cache["all_expert_logits"].float().to(device)
        candidates = torch.tensor(data["candidates"], dtype=torch.long, device=device)
        for variant in args.variants:
            tick = time.time()
            prediction, metric = evaluate_decision(
                variant=variant,
                owner_probability=deployed["owner_posterior"],
                class_probability=deployed["class_posterior"],
                owner_training_logits=deployed["owner_logits_training_only"],
                all_expert_logits=all_logits,
                owner_map=data["mapping"],
                candidate_ids=candidates,
                labels=labels,
            )
            if variant == "D1":
                if production_hard is None or not torch.equal(
                    prediction["selected_owner"], production_hard["hard_owner"].cpu()
                ):
                    raise RuntimeError(
                        "D1 does not exactly replay production hard_class_mapping"
                    )
            if variant == "D0":
                frozen_prediction = torch.load(
                    router_root / f"session_{session:02d}/val_predictions.pt",
                    map_location="cpu",
                    weights_only=False,
                )
                for key in ("selected_owner", "router_prediction"):
                    if not torch.equal(prediction[key], frozen_prediction[key]):
                        raise RuntimeError(f"D0 does not exactly replay A0 {key}")
            variant_root = output_root / variant / f"seed_{args.seed}" / f"session_{session:02d}"
            variant_root.mkdir(parents=True, exist_ok=True)
            prediction_path = variant_root / "val_predictions.pt"
            atomic_torch_save(prediction_path, prediction)
            row = {
                "status": "PASSED",
                "session": session,
                "metrics": metric,
                "decision_replay_seconds": time.time() - tick,
                "router_checkpoint": str(checkpoint_path),
                "router_checkpoint_sha256": sha256_file(checkpoint_path),
                "prediction_sha256": sha256_file(prediction_path),
                "official_test_accessed": False,
                "decision_mode": (
                    "hard_class_mapping" if variant == "D1" else "marginalization"
                ),
                "production_decision_path_parity": variant in {"D0", "D1"},
            }
            atomic_json_dump(variant_root / "metrics.json", row)
            per_variant[variant]["predictions"].append(prediction)
            per_variant[variant]["metrics"].append(metric)
            per_variant[variant]["sessions"].append(row)
        del data, model, checkpoint, deployed, production_hard, all_logits
        gc.collect()
        torch.cuda.empty_cache()
    progress, cumulative = [], 0
    for row in protocol["sessions"]:
        cumulative += int(row["stream_sample_count"])
        progress.append(cumulative)
    final_state = torch.load(
        router_root / "session_10/checkpoint.pt",
        map_location="cpu",
        weights_only=False,
    )["model_state"]
    router_parameters = sum(int(tensor.numel()) for tensor in final_state.values())
    results = {}
    for variant in args.variants:
        current = per_variant[variant]
        summary = aggregate(
            metrics=current["metrics"],
            predictions=current["predictions"],
            plan=plan,
            progress=progress,
            owner_map=owner_map,
        )
        activated = int(current["metrics"][-1]["activated_experts"])
        result = {
            "status": "PASSED",
            "format": "mosaic_ablation_decision_eval_result_v1",
            "evaluation_split": "VAL",
            "official_test_accessed": False,
            "dataset": args.dataset,
            "variant": variant,
            "seed": args.seed,
            "anchor": str(anchor.get("anchor_id", "A0")),
            "decision_mode": (
                "hard_class_mapping" if variant == "D1" else "marginalization"
            ),
            "production_decision_path_parity": variant in {"D0", "D1"},
            "anchor_manifest": str(anchor_path),
            "anchor_manifest_sha256": sha256_file(anchor_path),
            "protocol_sha256": sha256_file(protocol_path),
            "owner_map_sha256": seed_row["owner_map"]["sha256"],
            "expert_bank_identity": seed_row["expert_bank"]["identity"],
            "router_result_identity": seed_row["router"]["result_identity"],
            "metrics": summary,
            "sessions": current["sessions"],
            "router_parameters": router_parameters,
            "activated_experts": activated,
            "relative_expert_compute": float(activated),
            "decision_replay_seconds": sum(row["decision_replay_seconds"] for row in current["sessions"]),
            "expert_inference_timing_mode": "validated_logit_cache_replay",
            "peak_gpu_memory_mib": torch.cuda.max_memory_allocated(device) / 1048576.0,
            "completed_at": now(),
        }
        result["result_identity"] = sha256_json({
            "dataset": args.dataset,
            "variant": variant,
            "seed": args.seed,
            "anchor_manifest_sha256": result["anchor_manifest_sha256"],
            "owner_map_sha256": result["owner_map_sha256"],
            "expert_bank_identity": result["expert_bank_identity"],
            "router_result_identity": result["router_result_identity"],
        })
        target = output_root / variant / f"seed_{args.seed}/result.json"
        atomic_json_dump(target, result)
        results[variant] = {"result": str(target), "status": "PASSED"}
    return {
        "status": "PASSED",
        "dataset": args.dataset,
        "seed": args.seed,
        "variants": results,
        "elapsed_seconds": time.time() - started,
        "official_test_accessed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--output-root", default="ablation/results/eval")
    parser.add_argument(
        "--variants", nargs="+", choices=DECISIONS, default=list(DECISIONS)
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    try:
        result = run(args)
    except Exception as error:
        failure = Path(args.output_root) / args.dataset / "decision_replay" / f"seed_{args.seed}_failure.json"
        failure.parent.mkdir(parents=True, exist_ok=True)
        atomic_json_dump(failure, {
            "status": "FAILED_ENGINEERING", "error_type": type(error).__name__,
            "error": str(error), "official_test_accessed": False, "failed_at": now(),
        })
        raise
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
