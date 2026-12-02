#!/usr/bin/env python3
"""Frozen-config, one-seed Official TEST worker for cache_fvs Routers."""

from __future__ import annotations

import argparse
import gc
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from mosaic_clip.training.expert_training.trainer import require_cuda
from mosaic_clip.utils.artifacts import atomic_json_dump, atomic_torch_save, sha256_file, sha256_json

from .evaluation import aggregate, evaluate_session
from .evidence import load_prefix, reconstruct_test
from .artifact_lineage import require_artifact_eligible
from .router_training import load_protocol, owner_values, session_data, text_prototypes, train


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run(args: argparse.Namespace) -> dict[str, Any]:
    role = getattr(args, "evaluation_role", "mainline")
    allowed_seeds = (0, 1, 2, 42, 3407) if role == "mainline" else (0, 1, 2)
    if int(args.seed) not in allowed_seeds:
        raise RuntimeError(
            f"seed {args.seed} is invalid for {role} evaluation; expected {allowed_seeds}"
        )
    output = Path(args.output).resolve()
    require_artifact_eligible(output, "formal_evaluation")
    require_artifact_eligible(args.freeze, "formal_evaluation")
    require_artifact_eligible(args.owner_map, "formal_evaluation")
    require_artifact_eligible(args.development_cache, "formal_evaluation")
    require_artifact_eligible(args.test_cache, "formal_evaluation")
    result_path = output / "result.json"
    if result_path.is_file():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("status") == "PASSED":
            return result
    output.mkdir(parents=True, exist_ok=True)
    freeze_path = Path(args.freeze).resolve()
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if (
        freeze.get("status") != "CONFIG_FROZEN_BEFORE_TEST"
        or freeze.get("official_test_accessed") is not False
        or freeze.get("test_used_for_selection") is not False
        or freeze.get("configuration_frozen_before_test") is not True
        or freeze.get("dataset") != args.dataset
        or freeze.get("architecture") != args.architecture
    ):
        raise RuntimeError("formal worker received an invalid pre-TEST config freeze")
    candidate = freeze["candidate"]
    if candidate.get("router_memory_backend") != "cache_fvs":
        raise RuntimeError("formal worker refuses a non-cache_fvs config")
    protocol_path = Path(args.protocol).resolve()
    protocol = load_protocol(protocol_path, args.seed)
    plan = [list(map(int, row)) for row in protocol["session_plan"]]
    classes = max(value for row in plan for value in row) + 1
    owner_path = Path(args.owner_map).resolve()
    owner = owner_values(owner_path, classes)
    memory_root = Path(args.memory_root).resolve()
    text_path = Path(args.text).resolve()
    text = text_prototypes(text_path, classes)
    development_root = Path(args.development_cache).resolve()
    test_primitive_path = Path(args.test_primitive).resolve()
    primitive = torch.load(test_primitive_path, map_location="cpu", weights_only=False)
    if (
        primitive.get("evaluation_split") != "OFFICIAL_TEST"
        or primitive.get("official_test_accessed") is not True
        or len(primitive["sample_id"]) != int(args.test_rows)
        or primitive["sample_id"].unique().numel() != int(args.test_rows)
        or list(map(int, primitive["class_order"])) != list(range(classes))
    ):
        raise RuntimeError("Official TEST Stable primitive identity differs")
    test_cache_root = Path(args.test_cache).resolve()
    device = require_cuda(args.device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    predictions = []
    metrics = []
    sessions = []
    for session in range(1, 11):
        session_root = output / f"session_{session:02d}"
        prediction_path = session_root / "predictions.pt"
        metric_path = session_root / "metrics.json"
        if prediction_path.is_file() and metric_path.is_file():
            prediction = torch.load(prediction_path, map_location="cpu", weights_only=False)
            metric_row = json.loads(metric_path.read_text(encoding="utf-8"))
            predictions.append(prediction)
            metrics.append(metric_row["metrics"])
            sessions.append(metric_row)
            continue
        session_root.mkdir(parents=True, exist_ok=True)
        data = session_data(
            memory_root=memory_root,
            development_root=development_root,
            text=text,
            owner_map=owner,
            plan=plan,
            session=session,
            seed=args.seed,
            device=device,
        )
        tick = time.time()
        model, report = train(
            architecture=args.architecture,
            data=data,
            seed=args.seed,
            session=session,
            candidate=candidate,
        )
        cache_path = test_cache_root / f"session_{session:02d}.pt"
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        if (
            cache.get("official_test_accessed") is not True
            or int(cache["seed"]) != int(args.seed)
            or int(cache["session"]) != session
            or list(map(int, cache["candidates"])) != data["candidates"]
        ):
            raise RuntimeError("session-matched Official TEST expert cache differs")
        test_ids = cache["sample_id"].long()
        if not torch.equal(
            primitive["class_id"].long().index_select(0, test_ids), cache["label"].long()
        ):
            raise RuntimeError("Official TEST primitive/cache labels differ")
        raw, valid, reconstruction = reconstruct_test(
            primitive=primitive,
            prefix=load_prefix(memory_root, session),
            candidates=data["candidates"],
            test_ids=test_ids,
            text_prototypes=text,
        )
        value = data["normalizer"].transform(raw.to(device), valid.to(device))
        base = primitive["frozen_clip_class_logits"].float().index_select(0, test_ids).to(device)
        prediction, metric = evaluate_session(
            architecture=args.architecture,
            model=model,
            value=value,
            frozen_clip_logits=base,
            cache=cache,
            exposure=data["exposure"],
            owner_map=data["mapping"],
            candidates=data["candidates"],
            batch_size=int(candidate["batch_size"]),
            decision_mode=str(candidate.get("decision_mode", "marginalization")),
        )
        checkpoint = {
            "format": "cache_fvs_formal_router_checkpoint_v1",
            "dataset": args.dataset,
            "architecture": args.architecture,
            "seed": int(args.seed),
            "session": session,
            "freeze_sha256": sha256_file(freeze_path),
            "model_state": {name: value.detach().cpu() for name, value in model.state_dict().items()},
            "normalizer": data["normalizer"].state_dict(),
            "training_report": report,
            "decision_mode": str(candidate.get("decision_mode", "marginalization")),
            "official_test_accessed": True,
            "test_used_for_selection": False,
        }
        atomic_torch_save(session_root / "router.pt", checkpoint)
        atomic_torch_save(prediction_path, prediction)
        row = {
            "status": "PASSED", "evaluation_split": "OFFICIAL_TEST",
            "session": session, "metrics": metric,
            "best_epoch": int(report["best_epoch"]),
            "epochs_ran": int(report["epochs_ran"]),
            "elapsed_seconds": time.time() - tick,
            "router_sha256": sha256_file(session_root / "router.pt"),
            "prediction_sha256": sha256_file(prediction_path),
            "expert_cache_sha256": sha256_file(cache_path),
            "reconstruction_identity": reconstruction,
            "official_test_accessed": True,
            "test_used_for_selection": False,
        }
        atomic_json_dump(metric_path, row)
        predictions.append(prediction)
        metrics.append(metric)
        sessions.append(row)
        del model, data, raw, valid, value, base, cache, checkpoint, prediction
        gc.collect()
        torch.cuda.empty_cache()
    progress = []
    cumulative = 0
    for row in protocol["sessions"]:
        cumulative += int(row["stream_sample_count"])
        progress.append(cumulative)
    summary = aggregate(
        metrics=metrics, predictions=predictions, plan=plan,
        progress=progress, owner_map=owner,
    )
    result = {
        "status": "PASSED",
        "format": "cache_fvs_router_formal_seed_result_v1",
        "main_table_protocol": "MAIN_TABLE_PROTOCOL_ELIGIBLE",
        "evaluation_split": "OFFICIAL_TEST",
        "official_test_accessed": True,
        "test_used_for_training_selection_normalizer_prototype_or_calibration": False,
        "configuration_frozen_before_test": True,
        "dataset": args.dataset,
        "architecture": args.architecture,
        "seed": int(args.seed),
        "candidate_id": candidate["candidate_id"],
        "freeze_sha256": sha256_file(freeze_path),
        "protocol_sha256": sha256_file(protocol_path),
        "owner_map_sha256": sha256_file(owner_path),
        "memory_manifest_sha256": sha256_file(memory_root / "manifest.json"),
        "test_primitive_sha256": sha256_file(test_primitive_path),
        "test_cache_manifest_sha256": sha256_file(test_cache_root / "manifest.json"),
        "metrics": summary,
        "sessions": sessions,
        "elapsed_seconds": time.time() - started,
        "peak_gpu_memory_mib": torch.cuda.max_memory_allocated(device) / 1048576.0,
        "raw_image_reads_during_router_training": 0,
        "clip_forwards_during_router_training": 0,
        "expert_forwards_during_router_training": 0,
        "completed_at": now(),
    }
    result["result_identity"] = sha256_json({
        key: result[key] for key in (
            "dataset", "architecture", "seed", "candidate_id", "freeze_sha256",
            "protocol_sha256", "owner_map_sha256", "memory_manifest_sha256",
            "test_primitive_sha256", "test_cache_manifest_sha256",
        )
    })
    atomic_json_dump(result_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("cifar100", "imagenet-r"), required=True)
    parser.add_argument("--architecture", choices=("vanilla",), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--evaluation-role",
        choices=("mainline", "supplemental"),
        default="mainline",
    )
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--owner-map", required=True)
    parser.add_argument("--memory-root", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--development-cache", required=True)
    parser.add_argument("--test-primitive", required=True)
    parser.add_argument("--test-cache", required=True)
    parser.add_argument("--test-rows", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    try:
        result = run(args)
    except Exception as error:
        output = Path(args.output).resolve()
        output.mkdir(parents=True, exist_ok=True)
        atomic_json_dump(output / "failure.json", {
            "status": "FAILED", "error_type": type(error).__name__, "error": str(error),
            "configuration_changed": False, "failed_at": now(),
        })
        raise
    print(json.dumps({
        "status": result["status"], "dataset": result["dataset"],
        "architecture": result["architecture"], "seed": result["seed"],
        "evaluation_split": "OFFICIAL_TEST",
    }, sort_keys=True))


if __name__ == "__main__":
    main()
