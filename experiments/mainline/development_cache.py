#!/usr/bin/env python3
"""Build the scoped VAL all-expert-logit cache consumed by Router experiments."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset

from experiments._runtime.expert_logits import all_expert_logits
from mosaic_clip.data.datasets import get_dataset_for_gcl
from mosaic_clip.data.splits.canonical import stream_metadata
from mosaic_clip.models.lora.paired_lora import _transform
from mosaic_clip.training.expert_training.source import build_formal_run_model
from mosaic_clip.training.expert_training.trainer import require_cuda
from mosaic_clip.utils.artifacts import atomic_json_dump, atomic_torch_save, sha256_file
from mosaic_clip.utils.lineage import inspect_checkpoint_producer


SPLIT_NAMES = ("FIT", "VAL", "AUDIT")


def split_payload(path: Path) -> tuple[torch.Tensor, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    val = torch.tensor(payload["val_indices"][0], dtype=torch.long)
    identity = dict(payload["manifest"][0])
    if identity.get("official_test_accessed") is not False:
        raise RuntimeError("development split reports Official TEST access")
    return val, identity


def completed_expert(expert_root: Path, session: int) -> tuple[Path, str, dict[str, Any]]:
    index = json.loads((expert_root / "checkpoint_index.json").read_text(encoding="utf-8"))
    rows = [
        row for row in index["checkpoints"]
        if int(row["session"]) == int(session) - 1 and bool(row["session_complete"])
    ]
    if len(rows) != 1:
        raise RuntimeError(f"session {session} expert checkpoint is not frozen")
    checkpoint = Path(rows[0]["path"]).resolve()
    identity = sha256_file(checkpoint)
    if identity != rows[0]["sha256"]:
        raise RuntimeError(f"session {session} expert checkpoint hash differs")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    provenance = inspect_checkpoint_producer(payload, formal=True)
    if not provenance.get("formal_resume_eligible", False):
        raise RuntimeError("expert checkpoint lacks release-eligible producer identity")
    return checkpoint, identity, provenance


def valid(path: Path, checkpoint_sha: str, seed: int, session: int) -> bool:
    manifest_path = path / "manifest.json"
    evidence_path = path / "evidence.pt"
    if not manifest_path.is_file() or not evidence_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return (
        manifest.get("status") == "COMPLETE"
        and int(manifest.get("stream_seed", -1)) == int(seed)
        and int(manifest.get("session", -1)) == int(session)
        and manifest.get("generated_splits") == ["VAL"]
        and manifest.get("generated_artifacts") == ["all_expert_logits"]
        and manifest.get("parent_expert_checkpoint_sha256") == checkpoint_sha
        and manifest.get("official_test_accessed") is False
        and manifest.get("evidence_sha256") == sha256_file(evidence_path)
    )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--carrier-root", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sessions", nargs="+", type=int, required=True)
    parser.add_argument("--required-splits", nargs="+", choices=("VAL",), required=True)
    parser.add_argument(
        "--required-artifacts", nargs="+", choices=("all_expert_logits",), required=True
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if args.required_splits != ["VAL"] or args.required_artifacts != ["all_expert_logits"]:
        raise RuntimeError("release development cache supports only VAL/all_expert_logits")
    sessions = sorted(set(args.sessions))
    if not sessions or any(not 1 <= session <= 10 for session in sessions):
        raise ValueError("sessions must be a non-empty subset of 1..10")

    device = require_cuda(args.device)
    carrier = Path(args.carrier_root).resolve()
    expert_root = carrier / "expert_bank"
    protocol = Path(args.protocol).resolve()
    split_path = Path(args.split).resolve()
    cache_root = Path(args.output).resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    lock = (cache_root / ".exclusive_build.lock").open("w", encoding="utf-8")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    lock.write(str(os.getpid()))
    lock.flush()

    cfg = __import__("omegaconf").OmegaConf.load(expert_root / "resolved_config.yaml")
    cfg.artifacts.unified_protocol = str(protocol)
    cfg.artifacts.fit_val_split = str(split_path)
    dataset_name = str(cfg.dataset).lower().replace("_", "-")
    dataset_name = "imagenet-r" if dataset_name in {"imagenet-r", "imagenetr"} else dataset_name
    metadata = stream_metadata(cfg, int(args.seed), protocol)
    val_indices, split_identity = split_payload(split_path)
    completed: list[dict[str, Any]] = []

    for session in sessions:
        checkpoint, checkpoint_sha, provenance = completed_expert(expert_root, session)
        destination = cache_root / f"session_{session:02d}"
        if valid(destination, checkpoint_sha, args.seed, session):
            completed.append({"session": session, "status": "REUSED_VALID_COMPLETE"})
            continue
        if destination.exists() and any(destination.iterdir()):
            raise RuntimeError(f"partial or identity-mismatched cache exists: {destination}")
        destination.mkdir(parents=True, exist_ok=True)
        started = time.time()
        torch.cuda.reset_peak_memory_stats(device)
        (
            model, _frozen, _state, _observer, _unused, _plan, candidates, cfg,
            _expert_payload, _checkpoint,
        ) = build_formal_run_model(expert_root, device, session=session)
        resolution = model.clip.visual.input_resolution
        preprocess = _transform(
            int(resolution.item() if torch.is_tensor(resolution) else resolution)
        )
        if dataset_name == "imagenet-r":
            cfg.imagenetr_development_role = "official_train"
        dataset, _names = get_dataset_for_gcl(cfg, is_train=True, clip_transform=preprocess)
        exposed = torch.zeros(int(cfg.num_classes), dtype=torch.bool)
        exposed[torch.tensor(candidates, dtype=torch.long)] = True
        take = metadata["session"].index_select(0, val_indices).le(session - 1)
        take &= exposed.index_select(0, metadata["label"].index_select(0, val_indices))
        sample_ids = val_indices[take]
        loader = DataLoader(
            Subset(dataset, sample_ids.tolist()),
            batch_size=int(cfg.feature.extraction_batch_size),
            shuffle=False,
            num_workers=int(cfg.num_workers),
            pin_memory=True,
        )
        label_parts: list[torch.Tensor] = []
        observed_parts: list[torch.Tensor] = []
        logit_parts: list[torch.Tensor] = []
        for images, labels, ids in loader:
            images = images.to(device, non_blocking=True)
            logit_parts.append(
                all_expert_logits(model, images, list(map(int, candidates))).half().cpu()
            )
            label_parts.append(labels.long().cpu())
            observed_parts.append(torch.as_tensor(ids).long().cpu())
        observed = torch.cat(observed_parts)
        if not torch.equal(observed, sample_ids):
            raise RuntimeError("development cache loader changed VAL sample order")
        payload = {
            "format": "mosaic_clip_release_val_expert_logits_v1",
            "dataset": dataset_name,
            "stream_seed": int(args.seed),
            "session": session,
            "sample_id": sample_ids,
            "sample_session": metadata["session"].index_select(0, sample_ids),
            "split_code": torch.ones(len(sample_ids), dtype=torch.int8),
            "split_names": SPLIT_NAMES,
            "label": torch.cat(label_parts),
            "candidates": list(map(int, candidates)),
            "owner_map": json.loads(
                (carrier / "owner_assignment/owner_map.json").read_text(encoding="utf-8")
            )["class_to_owner"],
            "all_expert_logits": torch.cat(logit_parts),
            "generated_splits": ["VAL"],
            "generated_artifacts": ["all_expert_logits"],
            "official_test_accessed": False,
        }
        evidence_path = destination / "evidence.pt"
        atomic_torch_save(evidence_path, payload)
        manifest = {
            "status": "COMPLETE",
            "format": "mosaic_clip_release_val_expert_logits_manifest_v1",
            "dataset": dataset_name,
            "stream_seed": int(args.seed),
            "session": session,
            "rows": len(sample_ids),
            "split_rows": {"FIT": 0, "VAL": len(sample_ids), "AUDIT": 0},
            "generated_splits": ["VAL"],
            "generated_artifacts": ["all_expert_logits"],
            "counters": {
                "samples_visited": {"FIT": 0, "VAL": len(sample_ids), "AUDIT": 0},
                "all_expert_forward_batches": len(loader),
                "frozen_clip_image_forwards_for_base_fvs": 0,
                "base_fvs_writes": 0,
            },
            "candidates": list(map(int, candidates)),
            "parent_expert_checkpoint": str(checkpoint),
            "parent_expert_checkpoint_sha256": checkpoint_sha,
            "parent_expert_provenance": provenance,
            "evidence_sha256": sha256_file(evidence_path),
            "split_identity": split_identity,
            "split_sha256": sha256_file(split_path),
            "protocol_sha256": sha256_file(protocol),
            "class_order_sha256": metadata["expected"]["class_order_sha256"],
            "owner_map_sha256": sha256_file(carrier / "owner_assignment/owner_map.json"),
            "runtime_seconds": time.time() - started,
            "peak_memory_mib": torch.cuda.max_memory_allocated(device) / 1048576.0,
            "official_test_accessed": False,
            "formal_consumer_eligible": True,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        atomic_json_dump(destination / "manifest.json", manifest)
        completed.append({
            "session": session,
            "status": "COMPLETE",
            "runtime_seconds": manifest["runtime_seconds"],
        })
        del model, payload
        torch.cuda.empty_cache()
    print(json.dumps({
        "status": "COMPLETE",
        "generated_splits": ["VAL"],
        "generated_artifacts": ["all_expert_logits"],
        "sessions": completed,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
