#!/usr/bin/env python3
"""Released vanilla cache_fvs Router training."""

from __future__ import annotations

import argparse
import gc
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import torch

from mosaic_clip.evidence.features import causal_feature_normalizer
from mosaic_clip.routing.class_marginal_router.model import exposed_class_mask
from mosaic_clip.training.expert_training.trainer import require_cuda
from mosaic_clip.training.router_training.trainer import train_class_marginal_router
from mosaic_clip.utils.artifacts import atomic_json_dump, atomic_torch_save, sha256_file, sha256_json

from .evaluation import aggregate, evaluate_session, tensor_sha256
from .evidence import load_prefix, reconstruct
from .artifact_lineage import require_artifact_eligible


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_protocol(path: Path, seed: int) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if bool(payload.get("official_test_accessed", False)):
        raise RuntimeError("HPO protocol reports Official TEST access")
    rows = [row for row in payload["seed_protocols"] if int(row["seed"]) == int(seed)]
    if len(rows) != 1:
        raise RuntimeError(f"protocol has no unique seed {seed}")
    return rows[0]


def owner_values(path: Path, classes: int) -> list[int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw = payload.get("class_to_owner", payload)
    values = [int(raw[str(index)] if str(index) in raw else raw[index]) for index in range(classes)]
    owners = max(values) + 1
    counts = torch.bincount(torch.tensor(values), minlength=owners)
    if int(counts.sum()) != classes or int(counts.min()) <= 0:
        raise RuntimeError("owner map is incomplete")
    return values


def text_prototypes(path: Path, classes: int) -> torch.Tensor:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if bool(payload.get("official_test_accessed", False)):
        raise RuntimeError("training text state reports Official TEST access")
    value = payload.get("text_prototypes", payload.get("frozen_text_prototypes"))
    if value is None or tuple(value.shape) != (classes, 512):
        raise RuntimeError("Frozen text prototype shape differs")
    class_order = payload.get("class_order", list(range(classes)))
    if list(map(int, class_order)) != list(range(classes)):
        raise RuntimeError("Frozen text class order differs")
    return value.float()


def development_cache(root: Path, session: int, seed: int) -> dict[str, Any]:
    require_artifact_eligible(root, "router")
    session_root = root / f"session_{session:02d}"
    path = session_root / "evidence.pt"
    manifest_path = session_root / "manifest.json"
    if not path.is_file() or not manifest_path.is_file():
        raise RuntimeError("requested VAL all_expert_logits cache is missing; full-cache fallback is disabled")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("generated_splits") != ["VAL"]
        or manifest.get("generated_artifacts") != ["all_expert_logits"]
        or manifest.get("evidence_sha256") != sha256_file(path)
    ):
        raise RuntimeError("development cache scope differs from Stage-P consumer request")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if bool(payload.get("official_test_accessed", True)):
        raise RuntimeError("development cache has invalid TEST identity")
    if int(payload["stream_seed"]) != int(seed) or int(payload["session"]) != int(session):
        raise RuntimeError("development cache seed/session identity differs")
    if "all_expert_logits" not in payload:
        raise RuntimeError("consumer-requested all_expert_logits is absent; no implicit regeneration")
    return payload


def align_val_cache(
    *, source: Mapping[str, Any], sample_id: torch.Tensor, label: torch.Tensor,
    candidates: list[int], owners: int,
) -> dict[str, Any]:
    if list(map(int, source["candidates"])) != candidates:
        raise RuntimeError("development expert cache exposed-class order differs")
    lookup = {int(value): index for index, value in enumerate(source["sample_id"].tolist())}
    try:
        rows = torch.tensor([lookup[int(value)] for value in sample_id.tolist()], dtype=torch.long)
    except KeyError as error:
        raise RuntimeError("cache_fvs VAL sample is absent from expert cache") from error
    observed_label = source["label"].long().index_select(0, rows)
    observed_split = source["split_code"].long().index_select(0, rows)
    if not torch.equal(observed_label, label.cpu()) or not bool(observed_split.eq(1).all()):
        raise RuntimeError("aligned expert cache label/split differs")
    logits = source["all_expert_logits"].index_select(0, rows)
    if logits.shape != (len(rows), owners, len(candidates)):
        raise RuntimeError("aligned expert cache tensor shape differs")
    return {
        "label": observed_label,
        "all_expert_logits": logits,
        "sample_id": source["sample_id"].index_select(0, rows),
    }


def training_config(candidate: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "optimizer": "AdamW",
        "learning_rate": float(candidate["learning_rate"]),
        "weight_decay": float(candidate["weight_decay"]),
        "batch_size": int(candidate["batch_size"]),
        "max_epochs": int(candidate["max_epochs"]),
        "min_epochs": int(candidate["min_epochs"]),
        "patience": int(candidate["patience"]),
        "shuffle_generator_seed_offset": 1907,
        "scheduler": "constant",
    }


def session_data(
    *, memory_root: Path, development_root: Path, text: torch.Tensor,
    owner_map: list[int], plan: list[list[int]], session: int, seed: int,
    device: torch.device,
) -> dict[str, Any]:
    classes = len(owner_map)
    owners = max(owner_map) + 1
    candidates = [int(value) for row in plan[:session] for value in row]
    prefix = load_prefix(memory_root, session)
    evidence = reconstruct(prefix, candidates=candidates, text_prototypes=text)
    exposed_set = set(candidates)
    legal = torch.tensor(
        [int(value) in exposed_set for value in evidence.class_id.tolist()], dtype=torch.bool
    )
    raw = evidence.value[legal].to(device)
    valid = evidence.valid[legal].to(device)
    labels = evidence.class_id[legal].long().to(device)
    splits = evidence.split_code[legal].long().to(device)
    arrival = evidence.arrival_session[legal].long().to(device).sub(1)
    fit, val = splits.eq(0), splits.eq(1)
    if not bool(fit.any()) or not bool(val.any()):
        raise RuntimeError("cache_fvs session lacks legal FIT or VAL rows")
    normalizer = causal_feature_normalizer(raw[fit], valid[fit])
    value = normalizer.transform(raw, valid)
    mapping = torch.tensor(owner_map, dtype=torch.long, device=device)
    source = development_cache(development_root, session, seed)
    aligned = align_val_cache(
        source=source,
        sample_id=evidence.sample_id[legal][val.cpu()],
        label=labels[val],
        candidates=candidates,
        owners=owners,
    )
    return {
        "value": value,
        "labels": labels,
        "target": mapping.index_select(0, labels),
        "base": evidence.frozen_clip_logits[legal].to(device).detach(),
        "fit": fit,
        "val": val,
        "arrival": arrival,
        "mapping": mapping,
        "exposure": exposed_class_mask(candidates, classes=classes, device=device),
        "candidates": candidates,
        "normalizer": normalizer,
        "eval_cache": aligned,
        "evidence_identity": dict(evidence.identity),
    }




def smoke_prefix_summary(
    *, metrics: list[dict[str, Any]], progress: list[int]
) -> dict[str, Any]:
    """Non-ranking prefix diagnostics; canonical ten-session aggregation is untouched."""
    if len(metrics) < 2 or len(metrics) != len(progress):
        raise RuntimeError("smoke prefix aggregation requires at least two aligned sessions")

    def curve(key: str) -> dict[str, Any]:
        values = [float(row[key]) for row in metrics]
        width = float(progress[-1] - progress[0])
        auc = sum(
            float(progress[i + 1] - progress[i]) * (values[i] + values[i + 1]) * 0.5
            for i in range(len(values) - 1)
        ) / width
        return {
            "Acc_avg": sum(values) / len(values),
            "Acc_AUC": auc,
            "Acc_fin": values[-1],
            "per_session": values,
            "Forgetting": None,
            "BWT": None,
            "smoke_prefix_only": True,
        }

    owner_top1 = [float(row["owner_top1"]) for row in metrics]
    routed = curve("routed_accuracy")
    owner_oracle = curve("owner_oracle_accuracy")
    all_oracle = curve("all_expert_oracle_accuracy")
    return {
        "Owner_Top1": {
            "Avg": sum(owner_top1) / len(owner_top1),
            "AUC": curve("owner_top1")["Acc_AUC"],
            "Final": owner_top1[-1],
            "per_session": owner_top1,
        },
        "Routed": routed,
        "Owner_Oracle": owner_oracle,
        "All_Expert_Oracle": all_oracle,
        "Router_Gap_Avg": owner_oracle["Acc_avg"] - routed["Acc_avg"],
        "Router_Gap_Final": owner_oracle["Acc_fin"] - routed["Acc_fin"],
        "per_session": metrics,
        "not_formal_aggregate": True,
    }

def train(
    *, architecture: str, data: Mapping[str, Any], seed: int, session: int,
    candidate: Mapping[str, Any],
):
    fit, val = data["fit"], data["val"]
    kwargs = {
        "value": data["value"][fit],
        "owner_target": data["target"][fit],
        "class_target": data["labels"][fit],
        "exposure": data["exposure"],
        "seed": int(seed),
        "session_id": int(session) - 1,
        "training": training_config(candidate),
        "epochs": None,
        "val_value": data["value"][val],
        "val_owner": data["target"][val],
        "lambda_class": float(candidate["class_loss_weight"]),
        "owners": int(data["mapping"].max()) + 1,
        "hidden": 512,
        "dropout": float(candidate["dropout"]),
        "label_smoothing": float(candidate["label_smoothing"]),
    }
    if architecture != "vanilla":
        raise ValueError("The release mainline supports only the frozen vanilla Router")
    return train_class_marginal_router(
        **kwargs,
        sampling="natural_cumulative",
        session_target=data["arrival"][fit],
        current_session_multiplier=1.0,
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output).resolve()
    require_artifact_eligible(output, "resume")
    result_path = output / "result.json"
    if not 2 <= int(args.max_sessions) <= 10:
        raise ValueError("Router max-sessions must be in 2..10")
    if result_path.is_file():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if (
            result.get("status") == "PASSED"
            and int(result.get("session_count", 10)) == int(args.max_sessions)
        ):
            require_artifact_eligible(result_path, "ranking")
            return result
    output.mkdir(parents=True, exist_ok=True)
    candidate_path = Path(args.candidate).resolve()
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    if candidate.get("router_memory_backend") != "cache_fvs":
        raise RuntimeError("HPO trial is not bound to cache_fvs")
    if candidate.get("scheduler") != "constant" or candidate.get("sampling") != "natural_cumulative":
        raise RuntimeError("HPO trial changed frozen Router semantics")
    protocol_path = Path(args.protocol).resolve()
    protocol = load_protocol(protocol_path, args.seed)
    plan = [list(map(int, row)) for row in protocol["session_plan"]]
    classes = max(value for row in plan for value in row) + 1
    if classes not in (100, 200):
        raise RuntimeError("unsupported frozen dataset class count")
    owner_path = Path(args.owner_map).resolve()
    require_artifact_eligible(owner_path, "router")
    owners = owner_values(owner_path, classes)
    text_path = Path(args.text).resolve()
    text = text_prototypes(text_path, classes)
    memory_root = Path(args.memory_root).resolve()
    development_root = Path(args.development_cache).resolve()
    require_artifact_eligible(development_root, "router")
    device = require_cuda(args.device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    predictions: list[dict[str, torch.Tensor]] = []
    metrics: list[dict[str, Any]] = []
    sessions: list[dict[str, Any]] = []
    for session in range(1, int(args.max_sessions) + 1):
        session_root = output / f"session_{session:02d}"
        prediction_path = session_root / "val_predictions.pt"
        metric_path = session_root / "metrics.json"
        if prediction_path.is_file() and metric_path.is_file():
            saved = torch.load(prediction_path, map_location="cpu", weights_only=False)
            metric = json.loads(metric_path.read_text(encoding="utf-8"))
            predictions.append(saved)
            metrics.append(metric["metrics"])
            sessions.append(metric)
            continue
        session_root.mkdir(parents=True, exist_ok=True)
        data = session_data(
            memory_root=memory_root,
            development_root=development_root,
            text=text,
            owner_map=owners,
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
        prediction, metric = evaluate_session(
            architecture=args.architecture,
            model=model,
            value=data["value"][data["val"]],
            frozen_clip_logits=data["base"][data["val"]],
            cache=data["eval_cache"],
            exposure=data["exposure"],
            owner_map=data["mapping"],
            candidates=data["candidates"],
            batch_size=int(candidate["batch_size"]),
            decision_mode=str(candidate.get("decision_mode", "marginalization")),
        )
        checkpoint = {
            "format": "cache_fvs_hpo_router_checkpoint_v1",
            "dataset": args.dataset,
            "architecture": args.architecture,
            "seed": int(args.seed),
            "session": session,
            "candidate_id": candidate["candidate_id"],
            "candidate_sha256": sha256_file(candidate_path),
            "model_state": {name: value.detach().cpu() for name, value in model.state_dict().items()},
            "normalizer": data["normalizer"].state_dict(),
            "training_report": report,
            "evidence_identity": data["evidence_identity"],
            "owner_map_sha256": sha256_file(owner_path),
            "development_cache_sha256": sha256_file(
                development_root / f"session_{session:02d}/evidence.pt"
            ),
            "decision_mode": str(candidate.get("decision_mode", "marginalization")),
            "official_test_accessed": False,
        }
        atomic_torch_save(session_root / "checkpoint.pt", checkpoint)
        atomic_torch_save(prediction_path, prediction)
        session_row = {
            "status": "PASSED",
            "session": session,
            "metrics": metric,
            "best_epoch": int(report["best_epoch"]),
            "epochs_ran": int(report["epochs_ran"]),
            "optimizer_steps": int(report.get("optimizer_steps", 0)),
            "elapsed_seconds": time.time() - tick,
            "checkpoint_sha256": sha256_file(session_root / "checkpoint.pt"),
            "prediction_sha256": sha256_file(prediction_path),
            "official_test_accessed": False,
        }
        atomic_json_dump(metric_path, session_row)
        predictions.append(prediction)
        metrics.append(metric)
        sessions.append(session_row)
        del data, model, checkpoint, prediction
        gc.collect()
        torch.cuda.empty_cache()
    progress = []
    cumulative = 0
    for row in protocol["sessions"][: int(args.max_sessions)]:
        cumulative += int(row["stream_sample_count"])
        progress.append(cumulative)
    summary = (
        aggregate(
            metrics=metrics,
            predictions=predictions,
            plan=plan,
            progress=progress,
            owner_map=owners,
        )
        if int(args.max_sessions) == 10
        else smoke_prefix_summary(metrics=metrics, progress=progress)
    )
    result = {
        "status": "PASSED",
        "format": (
            "cache_fvs_router_hpo_seed_result_v1"
            if int(args.max_sessions) == 10
            else "cache_fvs_router_smoke_prefix_result_v1"
        ),
        "evaluation_split": "VAL" if int(args.max_sessions) == 10 else "VAL_SMOKE",
        "official_test_accessed": False,
        "session_count": int(args.max_sessions),
        "selection_eligible": int(args.max_sessions) == 10,
        "dataset": args.dataset,
        "architecture": args.architecture,
        "seed": int(args.seed),
        "candidate_id": candidate["candidate_id"],
        "candidate": candidate,
        "candidate_sha256": sha256_file(candidate_path),
        "decision_mode": str(candidate.get("decision_mode", "marginalization")),
        "protocol_sha256": sha256_file(protocol_path),
        "owner_map_sha256": sha256_file(owner_path),
        "memory_manifest_sha256": sha256_file(memory_root / "manifest.json"),
        "text_prototypes_sha256": sha256_file(text_path),
        "development_cache_root": str(development_root),
        "metrics": summary,
        "sessions": sessions,
        "elapsed_seconds": time.time() - started,
        "peak_gpu_memory_mib": torch.cuda.max_memory_allocated(device) / 1048576.0,
        "raw_image_reads_during_router": 0,
        "clip_forwards_during_router": 0,
        "expert_forwards_during_router": 0,
        "completed_at": now(),
    }
    result["result_identity"] = sha256_json({
        key: result[key] for key in (
            "dataset", "architecture", "seed", "candidate_sha256",
            "protocol_sha256", "owner_map_sha256", "memory_manifest_sha256",
        )
    })
    atomic_json_dump(result_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("cifar100", "imagenet-r"), required=True)
    parser.add_argument("--architecture", choices=("vanilla",), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--owner-map", required=True)
    parser.add_argument("--memory-root", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--development-cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--max-sessions", type=int, default=10,
        help="S1..Sn prefix for Stage-1 smoke only; HPO default remains 10.",
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    try:
        result = run(args)
    except Exception as error:
        output = Path(args.output).resolve()
        output.mkdir(parents=True, exist_ok=True)
        atomic_json_dump(output / "failure.json", {
            "status": "FAILED", "error_type": type(error).__name__,
            "error": str(error), "official_test_accessed": False, "failed_at": now(),
        })
        raise
    print(json.dumps({
        "status": result["status"], "dataset": result["dataset"],
        "architecture": result["architecture"], "seed": result["seed"],
        "candidate_id": result["candidate_id"], "official_test_accessed": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
