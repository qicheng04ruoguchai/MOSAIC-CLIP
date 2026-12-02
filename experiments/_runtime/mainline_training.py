#!/usr/bin/env python3
"""One resumable MOSAIC-CLIP partition/expert candidate.

The worker is orchestration only.  It delegates owner assignment, EFB/expert
training, development expert-cache construction, and the frozen vanilla
cache_fvs Router probe to the accepted repository entrypoints.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

import mosaic_clip

from mosaic_clip.utils.artifacts import atomic_json_dump, sha256_file, sha256_json
from mosaic_clip.utils.lineage import assert_runtime_source_pin
from .artifact_lineage import require_artifact_eligible


ROOT = Path(__file__).resolve().parents[2]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_step(
    *, name: str, command: list[str], output: Path, state: dict[str, Any]
) -> None:
    state["current_step"] = name
    state["steps"].setdefault(name, {})["started_at"] = now()
    atomic_json_dump(output / "DAG_STATE.json", state)
    log = output / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"event": "START", "time": now(), "command": command}) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        completed = subprocess.run(
            command,
            cwd=ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
        handle.write(
            json.dumps(
                {
                    "event": "EXIT",
                    "time": now(),
                    "returncode": completed.returncode,
                }
            )
            + "\n"
        )
        handle.flush()
        os.fsync(handle.fileno())
    state["steps"][name].update(
        {
            "status": "PASSED" if completed.returncode == 0 else "FAILED",
            "completed_at": now(),
            "returncode": completed.returncode,
        }
    )
    if completed.returncode != 0:
        state["status"] = "FAILED_TECHNICAL"
        atomic_json_dump(output / "DAG_STATE.json", state)
        raise RuntimeError(f"{name} failed; see {log}")
    atomic_json_dump(output / "DAG_STATE.json", state)


def complete_carrier(path: Path, seed: int) -> bool:
    require_artifact_eligible(path, "resume")
    manifest = path / "CARRIER_MANIFEST.json"
    if not manifest.is_file():
        return False
    payload = read(manifest)
    return (
        payload.get("status") == "GCL_H2_DEVELOPMENT_CARRIER_COMPLETE"
        and int(payload.get("seed", -1)) == int(seed)
        and payload.get("official_test_accessed") is False
    )


def complete_development(path: Path, seed: int) -> bool:
    require_artifact_eligible(path, "router")
    for session in range(1, 11):
        manifest = path / f"session_{session:02d}/manifest.json"
        evidence = path / f"session_{session:02d}/evidence.pt"
        if not (manifest.is_file() and evidence.is_file()):
            return False
        payload = read(manifest)
        if (
            payload.get("status") != "COMPLETE"
            or payload.get("official_test_accessed") is not False
            or payload.get("generated_splits") != ["VAL"]
            or payload.get("generated_artifacts") != ["all_expert_logits"]
            or payload.get("evidence_sha256") != sha256_file(evidence)
        ):
            return False
    return True


def complete_probe(path: Path, dataset: str, architecture: str, seed: int) -> bool:
    require_artifact_eligible(path, "ranking")
    result = path / "result.json"
    if not result.is_file():
        return False
    payload = read(result)
    return (
        payload.get("status") == "PASSED"
        and payload.get("evaluation_split") == "VAL"
        and payload.get("official_test_accessed") is False
        and payload.get("dataset") == dataset
        and payload.get("architecture") == architecture
        and int(payload.get("seed", -1)) == int(seed)
    )


def checkpoint_hashes(carrier: Path) -> dict[str, str]:
    index = read(carrier / "expert_bank/checkpoint_index.json")
    rows = [
        row
        for row in index["checkpoints"]
        if bool(row.get("session_complete", False))
    ]
    if len(rows) != 10:
        raise RuntimeError("expert candidate lacks ten session-complete checkpoints")
    result = {}
    for row in rows:
        session = int(row["session"]) + 1
        checkpoint = Path(row["path"]).resolve()
        digest = sha256_file(checkpoint)
        if digest != row["sha256"]:
            raise RuntimeError("expert checkpoint index hash mismatch")
        result[str(session)] = digest
    return result


def maybe_seed_owner(
    parent: Path | None,
    explicit_source: Path | None,
    carrier: Path,
    seed: int,
) -> None:
    if parent is None and explicit_source is None:
        return
    if parent is not None and explicit_source is not None:
        raise RuntimeError("select only one owner-assignment reuse source")
    source = (
        explicit_source
        if explicit_source is not None
        else parent / f"seed_{seed}/carrier/owner_assignment"
    )
    destination = carrier / "owner_assignment"
    if destination.exists():
        return
    if not (source / "owner_map.json").is_file() or not (
        source / "commit_records.csv"
    ).is_file():
        raise RuntimeError("selected partition parent lacks the requested seed owner map")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination, copy_function=shutil.copy2)


def source_identity() -> dict[str, str]:
    package_root = Path(mosaic_clip.__file__).resolve().parent
    files = {
        "owner_trainer": package_root / "experts/owner_assignment/trainer.py",
        "online_partition": package_root / "experts/owner_assignment/online_partition.py",
        "expert_trainer": package_root / "training/expert_training/trainer.py",
        "efb_bank": package_root / "experts/early_frozen_basis/shared_basis.py",
        "lineage_guard": package_root / "utils/lineage.py",
        "carrier": ROOT / "experiments/mainline/expert_training.py",
        "development_cache": ROOT / "experiments/mainline/development_cache.py",
        "router_worker": ROOT / "experiments/_runtime/router_training.py",
        "worker": Path(__file__).resolve(),
    }
    runtime = assert_runtime_source_pin(
        package_root=package_root,
        trainer_path=files["expert_trainer"],
        module_paths={
            "expert_trainer": files["expert_trainer"],
            "efb_bank": files["efb_bank"],
            "owner_trainer": files["owner_trainer"],
            "online_partition": files["online_partition"],
            "lineage_guard": files["lineage_guard"],
        },
    )
    return {
        "active_package_root": str(package_root),
        **{name: sha256_file(path) for name, path in files.items()},
        "runtime_source_pin": runtime,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("cifar100", "imagenet-r"), required=True)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--seed-role",
        choices=("development", "formal"),
        default="development",
        help="Development uses seeds 0/1/2; formal uses the registered five-seed set.",
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--memory-root", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--vanilla-router", required=True)
    parser.add_argument(
        "--router-mode",
        choices=("vanilla_only",),
        default="vanilla_only",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--reuse-owner-parent")
    parser.add_argument("--reuse-owner-source")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    output = Path(args.output).resolve()
    require_artifact_eligible(output, "resume")
    result_path = output / "result.json"
    if result_path.is_file():
        result = read(result_path)
        if result.get("status") == "PASSED":
            require_artifact_eligible(result_path, "ranking")
            print(json.dumps(result, indent=2, sort_keys=True))
            return
    output.mkdir(parents=True, exist_ok=True)
    config_path = Path(args.config).resolve()
    cfg = OmegaConf.load(config_path)
    if str(cfg.dataset).lower().replace("_", "-") != args.dataset:
        raise RuntimeError("candidate config dataset differs")
    allowed_seeds = (0, 1, 2) if args.seed_role == "development" else (0, 1, 2, 42, 3407)
    if int(args.seed) not in allowed_seeds:
        raise RuntimeError(
            f"seed {args.seed} is invalid for {args.seed_role}; expected {allowed_seeds}"
        )
    protocol_path = Path(args.protocol).resolve()
    protocol = read(protocol_path)
    if bool(protocol.get("official_test_accessed", False)):
        raise RuntimeError("global HPO protocol is TEST-contaminated")
    if len(
        [
            row
            for row in protocol["seed_protocols"]
            if int(row["seed"]) == int(args.seed)
        ]
    ) != 1:
        raise RuntimeError("global HPO protocol lacks a unique requested seed")

    state = {
        "status": "RUNNING",
        "dataset": args.dataset,
        "candidate_id": args.candidate_id,
        "stage": args.stage,
        "seed": int(args.seed),
        "evaluation_split": "VAL",
        "official_test_accessed": False,
        "router_scope": args.router_mode,
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "source_identity": source_identity(),
        "steps": {},
        "started_at": now(),
    }
    atomic_json_dump(output / "DAG_STATE.json", state)
    carrier = output / "carrier"
    maybe_seed_owner(
        Path(args.reuse_owner_parent).resolve() if args.reuse_owner_parent else None,
        Path(args.reuse_owner_source).resolve() if args.reuse_owner_source else None,
        carrier,
        args.seed,
    )

    if not complete_carrier(carrier, args.seed):
        run_step(
            name="partition_and_expert",
            command=[
                sys.executable,
                "scripts/train_mainline.py",
                "experts",
                "--config",
                str(config_path),
                "--data-root",
                str(Path(str(cfg.dataset_root)).resolve()),
                "--protocol",
                str(protocol_path),
                "--output",
                str(carrier),
                "--device",
                args.device,
                "--seed",
                str(args.seed),
                "--trial-id",
                f"{args.candidate_id}_S{args.seed}",
                "--stage",
                args.stage,
                "--ledger",
                str(Path(args.ledger).resolve()),
            ],
            output=output,
            state=state,
        )
    else:
        state["steps"]["partition_and_expert"] = {
            "status": "REUSED_VALID_COMPLETE",
            "completed_at": now(),
        }
        atomic_json_dump(output / "DAG_STATE.json", state)

    # Use the single scoped VAL expert-logit cache namespace.
    development = output / "development_cache_val_all_expert_v1"
    if not complete_development(development, args.seed):
        run_step(
            name="development_expert_cache",
            command=[
                sys.executable,
                "scripts/train_mainline.py",
                "development-cache",
                "--carrier-root",
                str(carrier),
                "--protocol",
                str(protocol_path),
                "--split",
                str(Path(args.split).resolve()),
                "--output",
                str(development),
                "--sessions",
                *[str(value) for value in range(1, 11)],
                "--required-splits",
                "VAL",
                "--required-artifacts",
                "all_expert_logits",
                "--device",
                args.device,
                "--seed",
                str(args.seed),
            ],
            output=output,
            state=state,
        )
    else:
        state["steps"]["development_expert_cache"] = {
            "status": "REUSED_VALID_COMPLETE",
            "completed_at": now(),
        }
        atomic_json_dump(output / "DAG_STATE.json", state)

    probe_specs = [("vanilla", Path(args.vanilla_router).resolve())]

    probes = {}
    for architecture, candidate_path in probe_specs:
        probe = output / "router_probe" / architecture
        if not complete_probe(probe, args.dataset, architecture, args.seed):
            run_step(
                name=f"router_probe_{architecture}",
                command=[
                    sys.executable,
                    "-u",
                    "scripts/train_mainline.py",
                    "router",
                    "--dataset",
                    args.dataset,
                    "--architecture",
                    architecture,
                    "--seed",
                    str(args.seed),
                    "--candidate",
                    str(candidate_path),
                    "--protocol",
                    str(protocol_path),
                    "--owner-map",
                    str(carrier / "owner_assignment/owner_map.json"),
                    "--memory-root",
                    str(Path(args.memory_root).resolve()),
                    "--text",
                    str(Path(args.text).resolve()),
                    "--development-cache",
                    str(development),
                    "--output",
                    str(probe),
                    "--device",
                    args.device,
                ],
                output=output,
                state=state,
            )
        probes[architecture] = read(probe / "result.json")

    resolved = OmegaConf.to_container(
        OmegaConf.load(carrier / "expert_bank/resolved_config.yaml"), resolve=True
    )
    partition_config = {
        key: resolved.get(key)
        for key in (
            "partition",
            "partition_mixing_weight",
            "maturity_threshold",
            "eta_load",
            "num_experts",
            "expert_capacity",
        )
    }
    expert_config = {
        key: resolved.get(key)
        for key in (
            "lora_rank",
            "lora_mode",
            "lr",
            "weight_decay",
            "warmup_ratio",
            "min_lr_ratio",
            "grad_clip_norm",
            "expert_lr",
            "expert_weight_decay",
            "expert_warmup_ratio",
            "expert_min_lr_ratio",
            "expert_grad_clip_norm",
            "text_lr_scale",
            "maturity_samples",
            "freeze_mature_classes",
        )
    }
    owner_path = carrier / "owner_assignment/owner_map.json"
    commit_path = carrier / "owner_assignment/commit_records.csv"
    experts = checkpoint_hashes(carrier)
    development_hashes = {
        str(session): sha256_file(
            development / f"session_{session:02d}/evidence.pt"
        )
        for session in range(1, 11)
    }
    partition_hash = sha256_json(
        {
            "config": partition_config,
            "owner_map_sha256": sha256_file(owner_path),
            "commit_records_sha256": sha256_file(commit_path),
        }
    )
    expert_hash = sha256_json(
        {
            "partition_hash": partition_hash,
            "config": expert_config,
            "basis_freeze_sha256": sha256_file(
                carrier / "expert_bank/checkpoints/basis_freeze.pt"
            ),
            "session_checkpoints": experts,
        }
    )
    result = {
        "status": "PASSED",
        "format": "mosaic_pipeline_global_hpo_upstream_seed_v1",
        "dataset": args.dataset,
        "candidate_id": args.candidate_id,
        "stage": args.stage,
        "seed": int(args.seed),
        "evaluation_split": "VAL",
        "official_test_accessed": False,
        "config_sha256": sha256_file(config_path),
        "protocol_sha256": sha256_file(protocol_path),
        "memory_manifest_sha256": sha256_file(
            Path(args.memory_root).resolve() / "manifest.json"
        ),
        "partition_config": partition_config,
        "expert_config": expert_config,
        "partition_hash": partition_hash,
        "owner_map_sha256": sha256_file(owner_path),
        "commit_records_sha256": sha256_file(commit_path),
        "expert_hash": expert_hash,
        "expert_checkpoint_sha256": experts,
        "development_cache_hash": sha256_json(development_hashes),
        "router_scope": args.router_mode,
        "router_probes": {
            architecture: {
                "candidate_id": payload["candidate_id"],
                "candidate_sha256": payload["candidate_sha256"],
                "result_identity": payload["result_identity"],
                "Routed_Acc_avg": payload["metrics"]["Routed"]["Acc_avg"],
                "Routed_Acc_AUC": payload["metrics"]["Routed"]["Acc_AUC"],
                "Routed_Acc_fin": payload["metrics"]["Routed"]["Acc_fin"],
                "Forgetting": payload["metrics"]["Routed"]["Forgetting"],
                "BWT": payload["metrics"]["Routed"]["BWT"],
                "Routed_per_session": payload["metrics"]["Routed"]["per_session"],
                "Routed_cohort_matrix": payload["metrics"]["Routed"]["cohort_matrix"],
                "Deploy_Owner_Avg": payload["metrics"]["Owner_Top1"]["Avg"],
                "Deploy_Owner_AUC": payload["metrics"]["Owner_Top1"]["AUC"],
                "Deploy_Owner_Final": payload["metrics"]["Owner_Top1"]["Final"],
                "Owner_Oracle_Acc_avg": payload["metrics"]["Owner_Oracle"][
                    "Acc_avg"
                ],
                "All_Expert_Oracle_Acc_avg": payload["metrics"][
                    "All_Expert_Oracle"
                ]["Acc_avg"],
                "elapsed_seconds": payload["elapsed_seconds"],
            }
            for architecture, payload in probes.items()
        },
        "shared_upstream": True,
        "paired_shared_upstream": False,
        "source_identity": source_identity(),
        "completed_at": now(),
    }
    result["result_identity"] = sha256_json(
        {
            "dataset": result["dataset"],
            "candidate_id": result["candidate_id"],
            "seed": result["seed"],
            "partition_hash": partition_hash,
            "expert_hash": expert_hash,
            "development_cache_hash": result["development_cache_hash"],
            "probe_identities": {
                key: value["result_identity"]
                for key, value in result["router_probes"].items()
            },
        }
    )
    atomic_json_dump(result_path, result)
    state.update(
        {
            "status": "PASSED",
            "current_step": None,
            "completed_at": result["completed_at"],
            "result_identity": result["result_identity"],
        }
    )
    atomic_json_dump(output / "DAG_STATE.json", state)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
