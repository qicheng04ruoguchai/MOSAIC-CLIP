"""Strict runtime-source and checkpoint-producer lineage guards.

Pure identity logic lives here so launchers, trainers, and read-only audit tools
share one fail-closed implementation.  No model or evaluator semantics live in
this module.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

PRODUCER_SCHEMA_VERSION = "mosaic_expert_producer_lineage_v1"
REQUIRED_PRODUCER_FIELDS = (
    "producer_schema_version",
    "trainer_sha256",
    "loaded_source_snapshot",
    "source_commit",
    "loaded_module_paths",
    "loaded_module_sha256",
    "dataset",
    "protocol_id",
    "protocol_hash",
    "stream_seed",
    "candidate_id",
    "partition_config_hash",
    "class_owner_map_hash",
    "expert_config_hash",
    "completed_session",
    "created_at",
)
RESUME_MATCH_FIELDS = (
    "trainer_sha256",
    "loaded_source_snapshot",
    "source_commit",
    "loaded_module_paths",
    "loaded_module_sha256",
    "dataset",
    "protocol_id",
    "protocol_hash",
    "stream_seed",
    "candidate_id",
    "partition_config_hash",
    "class_owner_map_hash",
    "expert_config_hash",
)

class LineageValidationError(RuntimeError):
    """Fail-closed source/provenance mismatch before optimizer restoration."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def actual_module_identity(module_paths: Mapping[str, str | Path]) -> tuple[dict[str, str], dict[str, str]]:
    paths = {name: str(Path(path).resolve()) for name, path in module_paths.items()}
    missing = [name for name, path in paths.items() if not Path(path).is_file()]
    if missing:
        raise LineageValidationError(f"loaded module path is missing: {missing}")
    return paths, {name: sha256_file(path) for name, path in paths.items()}


def assert_runtime_source_pin(
    *, package_root: str | Path, trainer_path: str | Path,
    module_paths: Mapping[str, str | Path], formal: bool | None = None,
) -> dict[str, Any]:
    """Verify actual resolved files, never a caller-provided source label alone."""
    formal = bool(int(os.environ.get("MOSAIC_FORMAL_SOURCE_PINNING", "0"))) if formal is None else formal
    actual_root = Path(package_root).resolve()
    actual_trainer = Path(trainer_path).resolve()
    paths, hashes = actual_module_identity(module_paths)
    runtime = {
        "package_root": str(actual_root),
        "trainer_path": str(actual_trainer),
        "trainer_sha256": sha256_file(actual_trainer),
        "loaded_module_paths": paths,
        "loaded_module_sha256": hashes,
        # The loaded snapshot is the resolved package root, not a caller label.
        "loaded_source_snapshot": str(actual_root),
        "source_commit": os.environ.get("MOSAIC_SOURCE_COMMIT", "NO_GIT_METADATA"),
        "formal_source_pinning": formal,
    }
    if not formal:
        return runtime
    required_env = (
        "MOSAIC_EXPECTED_PACKAGE_ROOT", "MOSAIC_EXPECTED_TRAINER_SHA256",
        "MOSAIC_EXPECTED_MODULE_SHA256_JSON", "MOSAIC_EXPECTED_SOURCE_COMMIT",
        "MOSAIC_SOURCE_COMMIT",
    )
    absent = [key for key in required_env if not os.environ.get(key)]
    if absent:
        raise LineageValidationError(f"formal source pin is incomplete: {absent}")
    mismatches = []
    expected_root = str(Path(os.environ["MOSAIC_EXPECTED_PACKAGE_ROOT"]).resolve())
    if str(actual_root) != expected_root:
        mismatches.append({"field":"package_root","checkpoint":expected_root,"runtime":str(actual_root)})
    expected_trainer = os.environ["MOSAIC_EXPECTED_TRAINER_SHA256"]
    if runtime["trainer_sha256"] != expected_trainer:
        mismatches.append({"field":"trainer_sha256","checkpoint":expected_trainer,"runtime":runtime["trainer_sha256"]})
    try:
        expected_modules = json.loads(os.environ["MOSAIC_EXPECTED_MODULE_SHA256_JSON"])
    except json.JSONDecodeError as error:
        raise LineageValidationError("invalid MOSAIC_EXPECTED_MODULE_SHA256_JSON") from error
    expected_for_loaded = {name: expected_modules.get(name) for name in hashes}
    if any(expected_for_loaded[name] != value for name, value in hashes.items()):
        mismatches.append({
            "field":"loaded_module_sha256",
            "checkpoint":expected_for_loaded,
            "runtime":hashes,
        })
    expected_commit = os.environ["MOSAIC_EXPECTED_SOURCE_COMMIT"]
    if runtime["source_commit"] != expected_commit:
        mismatches.append({"field":"source_commit","checkpoint":expected_commit,"runtime":runtime["source_commit"]})
    outside = {name:path for name,path in paths.items() if actual_root not in Path(path).resolve().parents and Path(path).resolve()!=actual_root}
    if outside:
        mismatches.append({"field":"loaded_module_paths","checkpoint":f"all under {actual_root}","runtime":outside})
    if mismatches:
        raise LineageValidationError("RUNTIME_SOURCE_PIN_MISMATCH " + json.dumps(mismatches, sort_keys=True))
    return runtime


def producer_context(
    *, source: Mapping[str, Any], dataset: str, protocol_id: str,
    protocol_hash: str, stream_seed: int, candidate_id: str,
    partition_config_hash: str, class_owner_map_hash: str,
    expert_config_hash: str,
) -> dict[str, Any]:
    return {
        "producer_schema_version": PRODUCER_SCHEMA_VERSION,
        "trainer_sha256": source["trainer_sha256"],
        "loaded_source_snapshot": source["loaded_source_snapshot"],
        "source_commit": source["source_commit"],
        "loaded_module_paths": dict(source["loaded_module_paths"]),
        "loaded_module_sha256": dict(source["loaded_module_sha256"]),
        "dataset": str(dataset), "protocol_id": str(protocol_id),
        "protocol_hash": str(protocol_hash), "stream_seed": int(stream_seed),
        "candidate_id": str(candidate_id),
        "partition_config_hash": str(partition_config_hash),
        "class_owner_map_hash": str(class_owner_map_hash),
        "expert_config_hash": str(expert_config_hash),
    }


def checkpoint_producer(context: Mapping[str, Any], *, completed_session: int) -> dict[str, Any]:
    result = dict(context)
    result.update({"completed_session": int(completed_session), "created_at": datetime.now(timezone.utc).isoformat()})
    return result


def inspect_checkpoint_producer(payload: Mapping[str, Any], *, formal: bool) -> dict[str, Any]:
    producer = payload.get("producer_identity")
    if not isinstance(producer, Mapping):
        if formal:
            raise LineageValidationError("FORMAL_RESUME_MISSING_PRODUCER_IDENTITY")
        return {"status":"MISSING_PRODUCER_IDENTITY","formal_resume_eligible":False}
    missing = [field for field in REQUIRED_PRODUCER_FIELDS if field not in producer]
    if missing:
        if formal:
            raise LineageValidationError(f"FORMAL_RESUME_INCOMPLETE_PRODUCER_IDENTITY: {missing}")
        return {"status":"INCOMPLETE_PRODUCER_IDENTITY","missing":missing,"formal_resume_eligible":False}
    return {"status":"COMPLETE","producer_identity":dict(producer),"formal_resume_eligible":True}


def validate_resume_producer(payload: Mapping[str, Any], runtime: Mapping[str, Any]) -> dict[str, Any]:
    audited = inspect_checkpoint_producer(payload, formal=True)
    checkpoint = audited["producer_identity"]
    mismatches = []
    for field in RESUME_MATCH_FIELDS:
        left, right = checkpoint.get(field), runtime.get(field)
        if left != right:
            mismatches.append({"field":field,"checkpoint":left,"runtime":right})
    if "session_index" in payload:
        expected_completed = int(payload["session_index"]) + 1
        if not bool(payload.get("session_complete", False)):
            mismatches.append({
                "field": "completed_session_boundary",
                "checkpoint": payload.get("session_complete"),
                "runtime": True,
            })
        elif int(checkpoint.get("completed_session", -1)) != expected_completed:
            mismatches.append({
                "field": "completed_session",
                "checkpoint": checkpoint.get("completed_session"),
                "runtime": expected_completed,
            })
    if mismatches:
        raise LineageValidationError("FORMAL_RESUME_LINEAGE_MISMATCH " + json.dumps(mismatches, sort_keys=True, default=str))
    return audited


def parent_descriptor(*, path: str | Path, file_sha256: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    producer = inspect_checkpoint_producer(payload, formal=True)["producer_identity"]
    return {
        "path": str(Path(path).resolve()), "sha256": str(file_sha256),
        "completed_session": int(producer["completed_session"]),
        "producer_identity_sha256": sha256_json(producer),
    }
