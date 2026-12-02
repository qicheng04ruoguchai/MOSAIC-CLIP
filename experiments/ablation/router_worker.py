#!/usr/bin/env python3
"""Run one pre-registered Router-only ablation on Stage 2 EVAL/VAL."""

from __future__ import annotations

import argparse
import gc
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from experiments.ablation.router_variants import (
    VARIANTS,
    deployment,
    memory_rows,
    parameter_count,
    select_evidence,
    train_variant,
)
from experiments._runtime.evaluation import (
    aggregate,
    calibration_ece,
    class_accuracy,
    tensor_sha256,
)
from experiments._runtime.evidence import (
    load_prefix,
    reconstruct,
    reconstruct_test,
)
from experiments._runtime.router_training import (
    align_val_cache,
    development_cache,
    load_protocol,
    owner_values,
    text_prototypes,
)
from mosaic_clip.evidence.features import causal_feature_normalizer
from mosaic_clip.routing.class_marginal_router.model import exposed_class_mask
from mosaic_clip.training.expert_training.trainer import require_cuda
from mosaic_clip.utils.artifacts import (
    atomic_json_dump,
    atomic_torch_save,
    sha256_file,
    sha256_json,
)


ROOT = Path(__file__).resolve().parents[2]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def session_data(
    *,
    variant: str,
    memory_root: Path,
    development_root: Path,
    text: torch.Tensor,
    owner_map: list[int],
    plan: list[list[int]],
    session: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    classes = len(owner_map)
    owners = max(owner_map) + 1
    candidates = [value for row in plan[:session] for value in row]
    evidence = reconstruct(
        load_prefix(memory_root, session),
        candidates=candidates,
        text_prototypes=text,
    )
    exposed = set(candidates)
    legal = torch.tensor(
        [int(value) in exposed for value in evidence.class_id.tolist()],
        dtype=torch.bool,
    )
    raw = evidence.value[legal].to(device)
    valid = evidence.valid[legal].to(device)
    raw, valid, evidence_variant = select_evidence(
        raw, valid, classes, variant
    )
    labels = evidence.class_id[legal].long().to(device)
    split = evidence.split_code[legal].long().to(device)
    arrival = evidence.arrival_session[legal].long().to(device).sub(1)
    fit, val = split.eq(0), split.eq(1)
    normalizer = causal_feature_normalizer(raw[fit], valid[fit])
    value = normalizer.transform(raw, valid)
    mapping = torch.tensor(owner_map, dtype=torch.long, device=device)
    aligned = align_val_cache(
        source=development_cache(development_root, session, seed),
        sample_id=evidence.sample_id[legal][val.cpu()],
        label=labels[val],
        candidates=candidates,
        owners=owners,
    )
    return {
        "value": value,
        "labels": labels,
        "target": mapping.index_select(0, labels),
        "fit": fit,
        "val": val,
        "arrival": arrival,
        "mapping": mapping,
        "exposure": exposed_class_mask(
            candidates, classes=classes, device=device
        ),
        "candidates": candidates,
        "normalizer": normalizer,
        "eval_cache": aligned,
        "evidence_identity": dict(evidence.identity),
        "evidence_variant": evidence_variant,
    }


@torch.inference_mode()
def evaluate(
    *,
    model,
    value: torch.Tensor,
    cache: dict[str, Any],
    exposure: torch.Tensor,
    owner_map: torch.Tensor,
    candidates: list[int],
    batch_size: int,
    mode: str,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    classes = int(owner_map.numel())
    owners = int(owner_map.max()) + 1
    labels = cache["label"].long().to(value.device)
    candidate_ids = torch.tensor(
        candidates, dtype=torch.long, device=value.device
    )
    all_logits = cache["all_expert_logits"].float().to(value.device)
    route_parts = []
    for rows in value.split(batch_size):
        route_parts.append(
            deployment(
                model=model,
                value=rows,
                exposure=exposure,
                owner_map=owner_map,
                mode=mode,
            )
        )
    owner_logits = torch.cat([row["owner_logits"] for row in route_parts])
    owner_probability = torch.cat(
        [row["owner_probability"] for row in route_parts]
    )
    selected = torch.cat([row["hard_owner"] for row in route_parts])
    hard_class_owner = torch.cat(
        [row.get("hard_class_owner", row["hard_owner"]) for row in route_parts]
    )
    marginal_owner = torch.cat(
        [row.get("marginal_owner", row["hard_owner"]) for row in route_parts]
    )
    owner_head_owner = torch.cat(
        [row.get("owner_head_owner", row["hard_owner"]) for row in route_parts]
    )
    target = owner_map.index_select(0, labels)
    rows = torch.arange(len(labels), device=value.device)
    routed_logits = all_logits[rows, selected]
    oracle_logits = all_logits[rows, target]
    routed_prediction = candidate_ids.index_select(
        0, routed_logits.argmax(1)
    )
    oracle_prediction = candidate_ids.index_select(
        0, oracle_logits.argmax(1)
    )
    target_position = torch.full(
        (classes,), -1, dtype=torch.long, device=value.device
    )
    target_position[candidate_ids] = torch.arange(
        len(candidate_ids), device=value.device
    )
    local_truth = target_position.index_select(0, labels)
    by_expert_prediction = all_logits.argmax(2)
    correct_by_expert = by_expert_prediction.eq(local_truth[:, None])
    has_correct = correct_by_expert.any(1)
    first_correct = correct_by_expert.float().argmax(1)
    confidence_fallback = all_logits.max(2).values.argmax(1)
    all_oracle_owner = torch.where(
        has_correct, first_correct, confidence_fallback
    )
    all_oracle_position = by_expert_prediction.gather(
        1, all_oracle_owner[:, None]
    ).squeeze(1)
    all_oracle_prediction = candidate_ids.index_select(
        0, all_oracle_position
    )
    route_correct = selected.eq(target)
    routed_correct = routed_prediction.eq(labels)
    true_probability = owner_probability.gather(
        1, target[:, None]
    ).squeeze(1)
    other = owner_probability.clone()
    other.scatter_(1, target[:, None], -1.0)
    payload = {
        "label": labels.cpu(),
        "router_prediction": routed_prediction.cpu(),
        "owner_oracle_prediction": oracle_prediction.cpu(),
        "all_expert_oracle_prediction": all_oracle_prediction.cpu(),
        "all_expert_oracle_selected_owner": all_oracle_owner.cpu(),
        "selected_owner": selected.cpu(),
        "owner_logits": owner_logits.cpu(),
        "hard_class_owner": hard_class_owner.cpu(),
        "marginal_owner": marginal_owner.cpu(),
        "owner_head_owner": owner_head_owner.cpu(),
        "router_class_accuracy": class_accuracy(
            labels.cpu(), routed_prediction.cpu(), classes
        ),
        "owner_oracle_class_accuracy": class_accuracy(
            labels.cpu(), oracle_prediction.cpu(), classes
        ),
        "all_expert_oracle_class_accuracy": class_accuracy(
            labels.cpu(), all_oracle_prediction.cpu(), classes
        ),
    }
    metrics = {
        "rows": int(len(labels)),
        "hard_owner_routing_accuracy": 100.0 * float(
            hard_class_owner.eq(target).float().mean()
        ),
        "marginal_owner_routing_accuracy": 100.0 * float(
            marginal_owner.eq(target).float().mean()
        ),
        "owner_head_routing_accuracy": 100.0 * float(
            owner_head_owner.eq(target).float().mean()
        ),
        "hard_marginal_agreement": 100.0 * float(hard_class_owner.eq(marginal_owner).float().mean()),
        "owner_head_hard_agreement": 100.0 * float(owner_head_owner.eq(hard_class_owner).float().mean()),
        "hard_marginal_disagreement_count": int(hard_class_owner.ne(marginal_owner).sum()),
        "owner_head_hard_disagreement_count": int(owner_head_owner.ne(hard_class_owner).sum()),
        "owner_top1": 100.0 * float(route_correct.float().mean()),
        "owner_top2": 100.0
        * float(
            owner_logits.topk(2, dim=1)
            .indices.eq(target[:, None])
            .any(1)
            .float()
            .mean()
        ),
        "owner_nll": float(F.nll_loss(owner_logits.float(), target)),
        "owner_ece": calibration_ece(owner_logits, target),
        "true_owner_margin": float(
            (true_probability - other.max(1).values).mean()
        ),
        "routed_accuracy": 100.0 * float(routed_correct.float().mean()),
        "owner_oracle_accuracy": 100.0
        * float(oracle_prediction.eq(labels).float().mean()),
        "all_expert_oracle_accuracy": 100.0
        * float(all_oracle_prediction.eq(labels).float().mean()),
        "router_gap": 100.0
        * float(oracle_prediction.eq(labels).float().mean())
        - 100.0 * float(routed_correct.float().mean()),
        "correct_route_accuracy": (
            100.0 * float(routed_correct[route_correct].float().mean())
            if bool(route_correct.any())
            else None
        ),
        "wrong_route_accuracy": (
            100.0 * float(routed_correct[~route_correct].float().mean())
            if bool((~route_correct).any())
            else None
        ),
        "owner_oracle_prediction_sha256": tensor_sha256(
            oracle_prediction
        ),
        "all_expert_oracle_prediction_sha256": tensor_sha256(
            all_oracle_prediction
        ),
        "activated_experts": 1,
    }
    return payload, metrics


def training_config(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        key: candidate[key]
        for key in (
            "learning_rate",
            "weight_decay",
            "batch_size",
            "max_epochs",
            "min_epochs",
            "patience",
        )
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.variant not in VARIANTS:
        raise ValueError(f"unsupported trainable variant: {args.variant}")
    output = Path(args.output).resolve()
    result_path = output / "result.json"
    if result_path.is_file():
        result = json.loads(result_path.read_text())
        if result.get("status") == "PASSED":
            return result
    output.mkdir(parents=True, exist_ok=True)
    official_test = args.evaluation_split == "OFFICIAL_TEST"
    if official_test and not all(
        (args.freeze, args.test_primitive, args.test_cache, args.test_rows)
    ):
        raise RuntimeError(
            "Official TEST ablation requires a pre-TEST freeze, primitive, cache, and row count"
        )
    candidate_path = Path(args.candidate).resolve()
    candidate = json.loads(candidate_path.read_text())
    freeze_path = None
    if official_test:
        freeze_path = Path(args.freeze).resolve()
        frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
        frozen_candidate_sha = frozen.get(
            "candidate_sha256", frozen.get("router_config_sha256")
        )
        if (
            frozen.get("status") != "CONFIG_FROZEN_BEFORE_TEST"
            or frozen.get("configuration_frozen_before_test") is not True
            or frozen.get("official_test_accessed") is not False
            or frozen.get("test_used_for_selection") is not False
            or frozen.get("dataset") != args.dataset
            or frozen_candidate_sha != sha256_file(candidate_path)
            or (frozen.get("variant") is not None and frozen.get("variant") != args.variant)
        ):
            raise RuntimeError("Official TEST ablation freeze identity differs")
    protocol_path = Path(args.protocol).resolve()
    protocol = load_protocol(protocol_path, args.seed)
    plan = [list(map(int, row)) for row in protocol["session_plan"]]
    classes = max(value for row in plan for value in row) + 1
    owner_path = Path(args.owner_map).resolve()
    owner_map = owner_values(owner_path, classes)
    memory_root = Path(args.memory_root).resolve()
    text_path = Path(args.text).resolve()
    text = text_prototypes(text_path, classes)
    development_root = Path(args.development_cache).resolve()
    test_primitive = None
    test_cache_root = None
    if official_test:
        test_primitive_path = Path(args.test_primitive).resolve()
        test_primitive = torch.load(
            test_primitive_path, map_location="cpu", weights_only=False
        )
        if (
            test_primitive.get("evaluation_split") != "OFFICIAL_TEST"
            or test_primitive.get("official_test_accessed") is not True
            or len(test_primitive["sample_id"]) != int(args.test_rows)
            or test_primitive["sample_id"].unique().numel()
            != int(args.test_rows)
            or list(map(int, test_primitive["class_order"]))
            != list(range(classes))
        ):
            raise RuntimeError("Official TEST primitive identity differs")
        test_cache_root = Path(args.test_cache).resolve()
    device = require_cuda(args.device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    predictions = []
    metrics = []
    sessions = []
    specification = VARIANTS[args.variant]
    decision_mode = str(args.decision_mode)
    deployment_mode = (
        "hard_class"
        if decision_mode == "hard_class_mapping"
        else specification.deployment
    )
    if (
        decision_mode == "hard_class_mapping"
        and specification.deployment == "direct_owner"
    ):
        raise RuntimeError(
            "hard_class_mapping requires a class-mediated Router"
        )
    resolved_lambda_class = (
        float(args.lambda_class) if args.lambda_class is not None
        else float(candidate["class_loss_weight"])
    )
    variant_metadata = {
        "internal_id": args.variant,
        "architecture": specification.architecture,
        "objective": specification.objective,
        "memory": specification.memory,
        "deployment": specification.deployment,
        "class_loss_weight": resolved_lambda_class,
        "checkpoint_metric": "cumulative_VAL_owner_cross_entropy",
        "decision_mode": decision_mode,
        "registered_paper_ablation": True,
    }
    evidence_variant = args.variant if args.variant.startswith("F") else "F0"
    for session in range(1, 11):
        session_root = output / f"session_{session:02d}"
        prediction_path = session_root / (
            "test_predictions.pt" if official_test else "val_predictions.pt"
        )
        metric_path = session_root / "metrics.json"
        if prediction_path.is_file() and metric_path.is_file():
            predictions.append(
                torch.load(
                    prediction_path, map_location="cpu", weights_only=False
                )
            )
            saved_metric = json.loads(metric_path.read_text())
            metrics.append(saved_metric["metrics"])
            sessions.append(saved_metric)
            continue
        session_root.mkdir(parents=True, exist_ok=True)
        data = session_data(
            variant=evidence_variant,
            memory_root=memory_root,
            development_root=development_root,
            text=text,
            owner_map=owner_map,
            plan=plan,
            session=session,
            seed=args.seed,
            device=device,
        )
        fit_rows = memory_rows(
            mode=specification.memory,
            fit=data["fit"],
            labels=data["labels"],
            arrival=data["arrival"],
            session_id=session - 1,
            seed=args.seed,
        )
        val_rows = torch.nonzero(data["val"], as_tuple=False).flatten()
        tick = time.time()
        model, report = train_variant(
            variant=args.variant,
            value=data["value"],
            owner_target=data["target"],
            class_target=data["labels"],
            exposure=data["exposure"],
            class_to_owner=data["mapping"],
            fit_rows=fit_rows,
            val_rows=val_rows,
            seed=args.seed,
            session_id=session - 1,
            training=training_config(candidate),
            owners=max(owner_map) + 1,
            classes=classes,
            hidden=(int(args.hidden) if args.hidden is not None else int(candidate["hidden_dimension"])),
            dropout=float(candidate["dropout"]),
            label_smoothing=float(candidate["label_smoothing"]),
            lambda_class=resolved_lambda_class,
        )
        if official_test:
            assert test_primitive is not None
            assert test_cache_root is not None
            cache_path = test_cache_root / f"session_{session:02d}.pt"
            cache = torch.load(
                cache_path, map_location="cpu", weights_only=False
            )
            if (
                cache.get("official_test_accessed") is not True
                or int(cache["seed"]) != int(args.seed)
                or int(cache["session"]) != session
                or list(map(int, cache["candidates"])) != data["candidates"]
            ):
                raise RuntimeError("session-matched Official TEST expert cache differs")
            test_ids = cache["sample_id"].long()
            if not torch.equal(
                test_primitive["class_id"].long().index_select(0, test_ids),
                cache["label"].long(),
            ):
                raise RuntimeError("Official TEST primitive/cache labels differ")
            test_raw, test_valid, reconstruction = reconstruct_test(
                primitive=test_primitive,
                prefix=load_prefix(memory_root, session),
                candidates=data["candidates"],
                test_ids=test_ids,
                text_prototypes=text,
            )
            test_raw, test_valid, test_variant = select_evidence(
                test_raw.to(device),
                test_valid.to(device),
                classes,
                evidence_variant,
            )
            if test_variant != data["evidence_variant"]:
                raise RuntimeError("training and Official TEST evidence schemas differ")
            test_value = data["normalizer"].transform(test_raw, test_valid)
            prediction, metric = evaluate(
                model=model,
                value=test_value,
                cache=cache,
                exposure=data["exposure"],
                owner_map=data["mapping"],
                candidates=data["candidates"],
                batch_size=int(candidate["batch_size"]),
                mode=deployment_mode,
            )
        else:
            cache_path = None
            reconstruction = None
            prediction, metric = evaluate(
                model=model,
                value=data["value"].index_select(0, val_rows),
                cache=data["eval_cache"],
                exposure=data["exposure"],
                owner_map=data["mapping"],
                candidates=data["candidates"],
                batch_size=int(candidate["batch_size"]),
                mode=deployment_mode,
            )
        checkpoint = {
            "format": "mosaic_ablation_router_checkpoint_v1",
            "dataset": args.dataset,
            "variant": args.variant,
            "router_variant_metadata": variant_metadata,
            "seed": args.seed,
            "session": session,
            "model_state": {
                name: value.detach().cpu()
                for name, value in model.state_dict().items()
            },
            "normalizer": data["normalizer"].state_dict(),
            "training_report": report,
            "evidence_identity": data["evidence_identity"],
            "evidence_variant": data["evidence_variant"],
            "evidence_mode": (
                "f_only" if evidence_variant == "F1" else "fvs"
            ),
            "evidence_dimension": int(data["value"].shape[1]),
            "decision_mode": decision_mode,
            "owner_map_sha256": sha256_file(owner_path),
            "candidate_sha256": sha256_file(candidate_path),
            "freeze_sha256": sha256_file(freeze_path) if freeze_path is not None else None,
            "official_test_accessed": official_test,
            "evaluation_split": args.evaluation_split,
        }
        atomic_torch_save(session_root / "checkpoint.pt", checkpoint)
        atomic_torch_save(prediction_path, prediction)
        session_row = {
            "status": "PASSED",
            "session": session,
            "metrics": metric,
            "best_epoch": report["best_epoch"],
            "epochs_ran": report["epochs_ran"],
            "optimizer_steps": report["optimizer_steps"],
            "router_parameters": parameter_count(model),
            "elapsed_seconds": time.time() - tick,
            "checkpoint_sha256": sha256_file(
                session_root / "checkpoint.pt"
            ),
            "prediction_sha256": sha256_file(prediction_path),
            "official_test_accessed": official_test,
            "evaluation_split": args.evaluation_split,
            "decision_mode": decision_mode,
            "evidence_mode": (
                "f_only" if evidence_variant == "F1" else "fvs"
            ),
            "evidence_dimension": int(data["value"].shape[1]),
            "expert_cache_sha256": (
                sha256_file(cache_path) if cache_path is not None else None
            ),
            "reconstruction_identity": reconstruction,
        }
        atomic_json_dump(metric_path, session_row)
        predictions.append(prediction)
        metrics.append(metric)
        sessions.append(session_row)
        del data, model, checkpoint, prediction
        if official_test:
            del cache, test_raw, test_valid, test_value
        gc.collect()
        torch.cuda.empty_cache()
    progress = []
    cumulative = 0
    for row in protocol["sessions"]:
        cumulative += int(row["stream_sample_count"])
        progress.append(cumulative)
    summary = aggregate(
        metrics=metrics,
        predictions=predictions,
        plan=plan,
        progress=progress,
        owner_map=owner_map,
    )
    result = {
        "status": "PASSED",
        "format": (
            "mosaic_ablation_router_formal_result_v1"
            if official_test
            else "mosaic_ablation_router_eval_result_v1"
        ),
        "evaluation_split": args.evaluation_split,
        "official_test_accessed": official_test,
        "test_used_for_training_selection_normalizer_prototype_or_calibration": False,
        "dataset": args.dataset,
        "variant": args.variant,
        "router_variant_metadata": variant_metadata,
        "router_worker_source_sha256": sha256_file(Path(__file__).resolve()),
        "router_variants_source_sha256": sha256_file(ROOT / "ablation/router_variants.py"),
        "shared_router_model_source_sha256": sha256_file(ROOT / "src/mosaic_clip/routing/class_marginal_router/model.py"),
        "evidence_mode": (
            "f_only" if evidence_variant == "F1" else "fvs"
        ),
        "decision_mode": decision_mode,
        "seed": args.seed,
        "candidate": candidate,
        "sensitivity_overrides": {"hidden": args.hidden, "lambda_class": args.lambda_class},
        "candidate_sha256": sha256_file(candidate_path),
        "freeze_sha256": sha256_file(freeze_path) if freeze_path is not None else None,
        "protocol_sha256": sha256_file(protocol_path),
        "owner_map_sha256": sha256_file(owner_path),
        "memory_manifest_sha256": sha256_file(
            memory_root / "manifest.json"
        ),
        "text_prototypes_sha256": sha256_file(text_path),
        "development_cache_root": str(development_root),
        "test_primitive_sha256": (
            sha256_file(args.test_primitive) if official_test else None
        ),
        "test_cache_manifest_sha256": (
            sha256_file(test_cache_root / "manifest.json")
            if official_test and test_cache_root is not None
            else None
        ),
        "metrics": summary,
        "sessions": sessions,
        "router_parameters": sessions[-1]["router_parameters"],
        "elapsed_seconds": time.time() - started,
        "peak_gpu_memory_mib": torch.cuda.max_memory_allocated(device)
        / 1048576.0,
        "raw_image_reads_during_router": 0,
        "clip_forwards_during_router": 0,
        "expert_forwards_during_router": 0,
        "completed_at": now(),
    }
    result["result_identity"] = sha256_json(
        {
            key: result[key]
            for key in (
                "dataset",
                "evaluation_split",
                "variant",
                "seed",
                "candidate_sha256",
                "freeze_sha256",
                "protocol_sha256",
                "owner_map_sha256",
                "memory_manifest_sha256",
                "test_primitive_sha256",
                "test_cache_manifest_sha256",
            )
        }
    )
    atomic_json_dump(result_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--variant", choices=tuple(sorted(VARIANTS)), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--owner-map", required=True)
    parser.add_argument("--memory-root", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--development-cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--evaluation-split",
        choices=("VAL", "OFFICIAL_TEST"),
        default="VAL",
    )
    parser.add_argument("--freeze")
    parser.add_argument("--test-primitive")
    parser.add_argument("--test-cache")
    parser.add_argument("--test-rows", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hidden", type=int)
    parser.add_argument("--lambda-class", type=float)
    parser.add_argument(
        "--decision-mode",
        choices=("marginalization", "hard_class_mapping"),
        default="marginalization",
        help=(
            "Deployment decision only. The default preserves the registered "
            "F1/FVS ablation behavior."
        ),
    )
    args = parser.parse_args()
    try:
        result = run(args)
    except Exception as error:
        output = Path(args.output).resolve()
        output.mkdir(parents=True, exist_ok=True)
        atomic_json_dump(
            output / "failure.json",
            {
                "status": "FAILED_ENGINEERING",
                "error_type": type(error).__name__,
                "error": str(error),
                "official_test_accessed":
                    args.evaluation_split == "OFFICIAL_TEST",
                "failed_at": now(),
            },
        )
        raise
    print(
        json.dumps(
            {
                "status": result["status"],
                "dataset": result["dataset"],
                "variant": result["variant"],
                "seed": result["seed"],
                "official_test_accessed": result["official_test_accessed"],
                "evaluation_split": result["evaluation_split"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
