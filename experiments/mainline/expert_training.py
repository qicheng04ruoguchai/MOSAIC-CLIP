#!/usr/bin/env python3
"""Train one release owner/expert carrier without constructing official TEST."""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from mosaic_clip.experts.owner_assignment.trainer import train_owner_assignment
from mosaic_clip.training.expert_training.trainer import run_efb_train_record
from mosaic_clip.utils.artifacts import sha256_file, sha256_json


ROOT = Path(__file__).resolve().parents[2]


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def isolate(path: Path, reason: str) -> Path:
    destination = path.with_name(path.name + f".invalid.{stamp()}")
    path.rename(destination)
    atomic_json(
        destination / "INVALIDATED.json",
        {"reason": reason, "isolated_at": datetime.now(timezone.utc).isoformat()},
    )
    return destination


def valid_owner(path: Path, seed: int, num_classes: int) -> bool:
    manifest = path / "runtime_manifest.json"
    owner = path / "owner_map.json"
    commits = path / "commit_records.csv"
    if not (manifest.is_file() and owner.is_file() and commits.is_file()):
        return False
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    owner_payload = json.loads(owner.read_text(encoding="utf-8"))
    return (
        payload.get("status") == "OWNER_ASSIGNMENT_COMPLETE"
        and int(payload.get("seed", -1)) == int(seed)
        and int(owner_payload.get("seed", -1)) == int(seed)
        and int(payload.get("official_test_rows_read", -1)) == 0
        and len(owner_payload.get("class_to_owner", {})) == int(num_classes)
    )


def valid_expert(path: Path, seed: int, expected_sessions: int = 10) -> bool:
    manifest = path / "manifest.json"
    index = path / "checkpoint_index.json"
    if not (manifest.is_file() and index.is_file()):
        return False
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    checkpoints = json.loads(index.read_text(encoding="utf-8"))["checkpoints"]
    completed = [row for row in checkpoints if bool(row["session_complete"])]
    return (
        payload.get("status") == ("complete" if int(expected_sessions) == 10 else "smoke_complete")
        and int(payload.get("seed", -1)) == int(seed)
        and payload.get("official_test_used") is False
        and len(completed) == int(expected_sessions)
        and max((int(row["session"]) for row in completed), default=-1) == int(expected_sessions) - 1
        and all(Path(row["path"]).is_file() and sha256_file(row["path"]) == row["sha256"] for row in completed)
    )


def resume_checkpoint(path: Path) -> Path | None:
    index = path / "checkpoint_index.json"
    identity = path / "run_identity.json"
    config = path / "resolved_config.yaml"
    phases = path / "phase_metrics.json"
    if not all(item.is_file() for item in (index, identity, config, phases)):
        return None
    rows = json.loads(index.read_text(encoding="utf-8")).get("checkpoints", [])
    completed = [row for row in rows if bool(row.get("session_complete"))]
    if not completed:
        return None
    latest = max(completed, key=lambda row: int(row["session"]))
    checkpoint = Path(latest["path"])
    if not checkpoint.is_file() or sha256_file(checkpoint) != latest["sha256"]:
        return None
    if len(json.loads(phases.read_text(encoding="utf-8"))) != int(latest["session"]) + 1:
        return None
    return checkpoint


def append_ledger(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "dataset", "stage", "round", "trial_id", "status", "stream_seed",
            "router_initialization_seed", "resolved_config_hash", "implementation_hash",
            "data_source_manifest", "owner_map_sha256", "class_order_sha256",
            "expert_f7_identity", "gpu", "start_time", "end_time", "result",
            "failure_type", "next_action",
        ])
        writer.writerow(row)


def _link_or_copy(source: Path, destination: Path) -> None:
    if destination.exists():
        if sha256_file(source) != sha256_file(destination):
            raise RuntimeError(f"existing materialized artifact differs: {destination}")
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def materialize(
    root: Path, owner: Path, expert: Path, protocol: Path, seed: int, sessions: int = 10
) -> dict[str, Any]:
    for source, destination in (
        (owner / "owner_map.json", root / "owner_map.json"),
        (owner / "commit_records.csv", root / "commit_records.csv"),
    ):
        if destination.exists():
            if sha256_file(source) != sha256_file(destination):
                raise RuntimeError(f"existing materialized identity differs: {destination}")
        else:
            shutil.copy2(source, destination)
    basis = expert / "checkpoints/basis_freeze.pt"
    if basis.is_file():
        _link_or_copy(basis, root / "early_frozen_basis.pt")
    elif int(sessions) == 10:
        raise RuntimeError("complete expert trajectory lacks basis-freeze checkpoint")
    protocol_payload = json.loads(protocol.read_text(encoding="utf-8"))
    row = next(item for item in protocol_payload["seed_protocols"] if int(item["seed"]) == int(seed))
    atomic_json(
        root / "session_plan.json",
        {"seed": int(seed), "session_plan": row["session_plan"], "sha256": row["session_plan_sha256"]},
    )
    atomic_json(
        root / "class_order.json",
        {"seed": int(seed), "class_order": row["class_order"], "sha256": row["class_order_sha256"]},
    )
    index = json.loads((expert / "checkpoint_index.json").read_text(encoding="utf-8"))
    completed = {int(item["session"]): item for item in index["checkpoints"] if item["session_complete"]}
    for session in range(1, int(sessions) + 1):
        session_root = root / f"session_{session:02d}"
        session_root.mkdir(parents=True, exist_ok=True)
        _link_or_copy(Path(completed[session - 1]["path"]), session_root / "expert.pt")
    return {
        "owner_map_sha256": sha256_file(root / "owner_map.json"),
        "commit_records_sha256": sha256_file(root / "commit_records.csv"),
        "early_frozen_basis_sha256": (
            sha256_file(root / "early_frozen_basis.pt")
            if (root / "early_frozen_basis.pt").is_file() else None
        ),
        "session_plan_sha256": row["session_plan_sha256"],
        "class_order_sha256": row["class_order_sha256"],
        "expert_checkpoint_sha256": {
            str(session): sha256_file(root / f"session_{session:02d}/expert.pt")
            for session in range(1, int(sessions) + 1)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mainline/cifar100.yaml")
    parser.add_argument("--data-root", required=True)
    parser.add_argument(
        "--protocol",
        default="artifacts/protocols/cifar100_runtime_protocol.json",
    )
    parser.add_argument(
        "--output",
        default="runs/mainline/cifar100/seed_0/carrier",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trial-id", default="MOSAIC_CLIP_CIFAR100_S0_CARRIER")
    parser.add_argument("--stage", default="MAINLINE_UPSTREAM")
    parser.add_argument(
        "--max-sessions", type=int, default=10,
        help="Session prefix for non-ranking smoke only; formal/HPO default remains 10.",
    )
    parser.add_argument("--ledger", default="runs/TRIAL_LEDGER.csv")
    args = parser.parse_args()
    if not 1 <= int(args.max_sessions) <= 10:
        raise ValueError("max-sessions must be in 1..10")
    if int(args.max_sessions) < 10 and "SMOKE" not in str(args.stage).upper():
        raise RuntimeError("partial session prefixes are allowed only for SMOKE stages")

    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    owner = root / "owner_assignment"
    expert = root / "expert_bank"
    protocol = Path(args.protocol).resolve()
    protocol_payload = json.loads(protocol.read_text(encoding="utf-8"))
    protocol_seed = next(
        row for row in protocol_payload["seed_protocols"]
        if int(row["seed"]) == int(args.seed)
    )
    protocol_class_order_sha = str(protocol_seed["class_order_sha256"])
    cfg = OmegaConf.load(args.config)
    cfg.dataset_root = str(Path(args.data_root).resolve())
    cfg.seeds = [int(args.seed)]
    cfg.artifacts.unified_protocol = str(protocol)
    dataset_name = str(cfg.dataset).lower().replace("_", "-")
    num_classes = int(cfg.num_classes)
    data_source_manifest = str(
        cfg.get("data_source_manifest", "outputs/dual_dataset_hpo/CIFAR100_DATA_SOURCE.json")
    )
    physical_gpu = int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
    resolved = OmegaConf.to_container(cfg, resolve=True)
    config_hash = sha256_json(resolved)
    actual_owner_source = Path(inspect.getsourcefile(train_owner_assignment) or "").resolve()
    actual_expert_source = Path(inspect.getsourcefile(run_efb_train_record) or "").resolve()
    implementation_hash = sha256_json({
        "owner": sha256_file(actual_owner_source),
        "expert": sha256_file(actual_expert_source),
        "runner": sha256_file(Path(__file__).resolve()),
    })
    run_identity = {
        "dataset": dataset_name,
        "candidate_id": str(args.trial_id),
        "trial_id": str(args.trial_id),
        "stage": str(args.stage),
        "development_stream_seed": int(args.seed),
        "observer_enabled": False,
        "official_test_accessed": False,
    }
    started = datetime.now(timezone.utc).isoformat()
    ledger_path = Path(args.ledger)
    if not ledger_path.is_absolute():
        ledger_path = ROOT / ledger_path
    append_ledger(ledger_path, {
        "dataset": dataset_name, "stage": args.stage, "round": "carrier",
        "trial_id": args.trial_id, "status": "RUNNING", "stream_seed": args.seed,
        "router_initialization_seed": args.seed, "resolved_config_hash": config_hash,
        "implementation_hash": implementation_hash,
        "data_source_manifest": data_source_manifest,
        "owner_map_sha256": "", "class_order_sha256": protocol_class_order_sha,
        "expert_f7_identity": "PENDING", "gpu": physical_gpu, "start_time": started, "end_time": "",
        "result": "", "failure_type": "", "next_action": "train owner assignment then EFB carrier",
    })

    if not valid_owner(owner, args.seed, num_classes):
        if owner.exists():
            isolate(owner, "incomplete or invalid non-resumable owner assignment")
        temporary = root / f"owner_assignment.tmp.{os.getpid()}"
        if temporary.exists():
            isolate(temporary, "stale owner-assignment temporary directory")
        train_owner_assignment(cfg, seed=args.seed, device=args.device, output=temporary)
        if not valid_owner(temporary, args.seed, num_classes):
            raise RuntimeError("owner assignment completed without a valid manifest")
        temporary.rename(owner)
    cfg.owner_map_source = str(owner / "owner_map.json")
    cfg.commit_records_source = str(owner / "commit_records.csv")
    partition_payload = {
        key: resolved.get(key)
        for key in (
            "partition", "partition_mixing_weight", "maturity_threshold",
            "eta_load", "num_experts", "expert_capacity",
        )
    }
    run_identity.update({
        "partition_config_hash": sha256_json(partition_payload),
        "class_owner_map_hash": sha256_file(cfg.owner_map_source),
        "expert_config_hash": config_hash,
    })

    if not valid_expert(expert, args.seed, args.max_sessions):
        resume = resume_checkpoint(expert) if expert.exists() else None
        if expert.exists() and resume is None:
            isolate(expert, "expert carrier has no valid completed session boundary")
        run_efb_train_record(
            cfg,
            seed=args.seed,
            device=args.device,
            output=expert,
            observer_enabled=False,
            resume_from=resume,
            run_identity=run_identity,
            max_sessions=int(args.max_sessions),
        )
    if not valid_expert(expert, args.seed, args.max_sessions):
        raise RuntimeError("expert carrier did not pass requested-session validation")

    identities = materialize(
        root, owner, expert, protocol, args.seed, sessions=int(args.max_sessions)
    )
    manifest = {
        "status": (
            "GCL_H2_DEVELOPMENT_CARRIER_COMPLETE"
            if int(args.max_sessions) == 10
            else f"GCL_H2_DEVELOPMENT_CARRIER_SMOKE_S{int(args.max_sessions)}"
        ),
        "seed": int(args.seed),
        "config_hash": config_hash,
        "implementation_hash": implementation_hash,
        "official_test_accessed": False,
        "session_count": int(args.max_sessions),
        "selection_eligible": int(args.max_sessions) == 10,
        "actual_loaded_sources": {
            "owner_trainer": str(actual_owner_source),
            "expert_trainer": str(actual_expert_source),
        },
        "identities": identities,
        "producer_identity": json.loads(
            (expert / "manifest.json").read_text(encoding="utf-8")
        ).get("producer_identity"),
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(root / "CARRIER_MANIFEST.json", manifest)
    append_ledger(ledger_path, {
        "dataset": dataset_name, "stage": args.stage, "round": "carrier",
        "trial_id": args.trial_id, "status": "PASSED", "stream_seed": args.seed,
        "router_initialization_seed": args.seed, "resolved_config_hash": config_hash,
        "implementation_hash": implementation_hash,
        "data_source_manifest": data_source_manifest,
        "owner_map_sha256": identities["owner_map_sha256"],
        "class_order_sha256": identities["class_order_sha256"],
        "expert_f7_identity": sha256_json(identities["expert_checkpoint_sha256"]), "gpu": physical_gpu,
        "start_time": started, "end_time": manifest["completed_at"],
        "result": "carrier_complete_no_official_test", "failure_type": "",
        "next_action": "build FIT/VAL/AUDIT F7 cache",
    })
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
