"""Fail-closed artifact eligibility and precise invalidation rules.

This module is deliberately metadata-only.  It never rewrites or deletes an
artifact and it never falls back to an invalid producer.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY = ROOT / "artifacts/lineage/invalidation_registry.json"
PURPOSE_FIELD = {
    "ranking": "ranking_eligible",
    "resume": "resume_eligible",
    "router": "router_consumer_eligible",
    "formal_evaluation": "formal_evaluation_eligible",
}
DEPENDENCY_INVALIDATION = {
    "source_or_trainer": ("expert", "all_expert_logits", "router", "evaluation"),
    "partition": ("owner_map", "expert", "all_expert_logits", "router", "evaluation"),
    "expert_config": ("expert", "all_expert_logits", "router", "evaluation"),
    "router_config": ("router", "evaluation"),
    "fvs_identity": ("fvs", "visual_spectrum", "normalizer", "router", "evaluation"),
}

class ArtifactIneligibleError(RuntimeError):
    pass


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def registry_path() -> Path:
    return Path(os.environ.get("MOSAIC_INVALIDATION_REGISTRY", DEFAULT_REGISTRY)).resolve()


def _sidecars(path: Path):
    current = path.resolve()
    if current.is_file():
        current = current.parent
    while True:
        sidecar = current / "INVALIDATION.json"
        if sidecar.is_file():
            yield sidecar
        if current == current.parent:
            break
        current = current.parent


def artifact_eligibility(path: str | Path, purpose: str) -> dict[str, Any]:
    if purpose not in PURPOSE_FIELD:
        raise ValueError(f"unknown artifact consumer purpose: {purpose}")
    target = Path(path).resolve()
    records = []
    for sidecar in _sidecars(target):
        records.append({"source": str(sidecar), **_read(sidecar)})
    registry = registry_path()
    if registry.is_file():
        payload = _read(registry)
        for row in payload.get("invalid_artifacts", []):
            root = Path(row["root"]).resolve()
            if target == root or root in target.parents:
                records.append({"source": str(registry), **row})
    field = PURPOSE_FIELD[purpose]
    blocking = [row for row in records if row.get(field) is False]
    return {
        "path": str(target),
        "purpose": purpose,
        "eligible": not blocking,
        "blocking_records": blocking,
        "records": records,
    }


def require_artifact_eligible(path: str | Path, purpose: str) -> dict[str, Any]:
    result = artifact_eligibility(path, purpose)
    if not result["eligible"]:
        concise = [
            {
                "status": row.get("status"),
                "reason": row.get("reason"),
                "source": row.get("source"),
            }
            for row in result["blocking_records"]
        ]
        raise ArtifactIneligibleError(
            "ARTIFACT_INELIGIBLE " + json.dumps(
                {"path": result["path"], "purpose": purpose, "blocking": concise},
                sort_keys=True,
            )
        )
    return result


def invalidated_components(change_kind: str) -> tuple[str, ...]:
    try:
        return DEPENDENCY_INVALIDATION[change_kind]
    except KeyError as error:
        raise ValueError(f"unknown upstream change kind: {change_kind}") from error
