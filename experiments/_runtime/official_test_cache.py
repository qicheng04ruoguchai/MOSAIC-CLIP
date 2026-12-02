#!/usr/bin/env python3
"""Resumable session-matched Official TEST expert-logit cache builder.

The scientific evaluator is unchanged.  The only extension over the original
builder is validating and reusing atomically completed session files after a
technical interruption.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .expert_logits import all_expert_logits
from mosaic_clip.data.datasets import get_dataset_for_gcl
from mosaic_clip.data.streams.online_dataset import OnlineIterDataset
from mosaic_clip.data.streams.si_blurry import OnlineTestSampler
from mosaic_clip.models.lora.paired_lora import _transform
from mosaic_clip.training.expert_training.source import build_formal_run_model
from mosaic_clip.training.expert_training.trainer import require_cuda
from mosaic_clip.utils.artifacts import atomic_json_dump, atomic_torch_save, sha256_file, sha256_json
from .artifact_lineage import require_artifact_eligible


def valid_session(path: Path, *, seed: int, session: int) -> dict | None:
    if not path.is_file():
        return None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return None
    if (
        payload.get("official_test_accessed") is not True
        or int(payload.get("seed", -1)) != int(seed)
        or int(payload.get("session", -1)) != int(session)
        or payload.get("carvs_included") is not False
        or len(payload.get("sample_id", [])) != len(payload.get("label", []))
        or int(payload["sample_id"].unique().numel()) != len(payload["sample_id"])
    ):
        return None
    return payload


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--freeze-gate", nargs="+", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    gates = [Path(path).resolve() for path in args.freeze_gate]
    if not gates or any(
        
        (lambda payload: payload.get("status") != "CONFIG_FROZEN_BEFORE_TEST"
         or payload.get("official_test_accessed") is not False
         or payload.get("test_used_for_selection") is not False)(
            json.loads(path.read_text(encoding="utf-8"))
        )
        for path in gates
    ):
        raise RuntimeError("all registered HPO configs must be frozen before TEST cache access")
    run = Path(args.run).resolve()
    output = Path(args.output).resolve()
    # This gate executes before CUDA setup, dataloader construction, or TEST access.
    require_artifact_eligible(run, "formal_evaluation")
    require_artifact_eligible(output, "formal_evaluation")
    manifest_path = output / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") == "COMPLETE":
            print(json.dumps({"status": "REUSED_VALID_COMPLETE", "output": str(output)}))
            return
        raise RuntimeError("invalid completed-cache manifest exists")
    output.mkdir(parents=True, exist_ok=True)
    device = require_cuda(args.device)
    rows = []
    started = time.time()
    total_reads = 0
    recovered_sessions = 0
    for session in range(1, 11):
        (
            model,
            frozen,
            state,
            _observer,
            _unused,
            plan,
            candidates,
            cfg,
            checkpoint_payload,
            checkpoint,
        ) = build_formal_run_model(run, device, session=session)
        del frozen, state, plan
        destination = output / f"session_{session:02d}.pt"
        payload = valid_session(destination, seed=int(cfg.seed), session=session)
        if payload is not None:
            if (
                list(map(int, payload["candidates"])) != list(map(int, candidates))
                or payload["expert_checkpoint_sha256"] != sha256_file(checkpoint)
            ):
                raise RuntimeError("resumable TEST cache session identity differs")
            recovered_sessions += 1
        else:
            if destination.exists():
                raise RuntimeError("invalid partial TEST session cache; refusing overwrite")
            dataset_name = str(cfg.dataset).lower().replace("_", "-")
            if dataset_name in {"imagenet-r", "imagenetr"}:
                cfg.imagenetr_development_role = "official_train"
                cfg.imagenetr_benchmark_access_role = "formal_evaluation"
            dataset, _names = get_dataset_for_gcl(cfg, is_train=False, clip_transform=None)
            resolution = model.clip.visual.input_resolution
            dataset.transform = _transform(
                int(resolution.item() if torch.is_tensor(resolution) else resolution)
            )
            online = OnlineIterDataset(dataset, iteration=1)
            batch_size = int(
                getattr(cfg.evaluation, "batch_size_max", cfg.feature.extraction_batch_size)
            )
            loader = DataLoader(
                online,
                batch_size=batch_size,
                sampler=OnlineTestSampler(online, candidates),
                num_workers=int(cfg.num_workers),
                pin_memory=True,
            )
            sample_parts, label_parts, logit_parts = [], [], []
            for images, labels, sample_ids in loader:
                images = images.to(device, non_blocking=True)
                sample_parts.append(torch.as_tensor(sample_ids).long().cpu())
                label_parts.append(labels.long().cpu())
                logit_parts.append(
                    all_expert_logits(model, images, list(map(int, candidates))).half().cpu()
                )
            payload = {
                "format": "mosaic_ce_v2_official_test_bank_cache_v1",
                "session": session,
                "seed": int(cfg.seed),
                "sample_id": torch.cat(sample_parts),
                "label": torch.cat(label_parts),
                "all_expert_logits": torch.cat(logit_parts),
                "candidates": list(map(int, candidates)),
                "owner_map": {
                    str(key): int(value)
                    for key, value in checkpoint_payload["final_owner_map"].items()
                },
                "expert_checkpoint": str(checkpoint),
                "expert_checkpoint_sha256": sha256_file(checkpoint),
                "carvs_included": False,
                "official_test_accessed": True,
            }
            atomic_torch_save(destination, payload)
            total_reads += len(payload["sample_id"])
        rows.append(
            {
                "session": session,
                "rows": len(payload["sample_id"]),
                "candidates": list(map(int, payload["candidates"])),
                "expert_checkpoint_sha256": payload["expert_checkpoint_sha256"],
                "cache_sha256": sha256_file(destination),
            }
        )
        del model, payload
        torch.cuda.empty_cache()
    manifest = {
        "status": "COMPLETE",
        "format": "cache_fvs_official_test_expert_cache_resumable_v1",
        "run": str(run),
        "run_manifest_sha256": sha256_file(run / "manifest.json"),
        "sessions": rows,
        "identity": sha256_json([row["cache_sha256"] for row in rows]),
        "raw_test_rows_read_this_invocation": total_reads,
        "recovered_completed_sessions": recovered_sessions,
        "configuration_freeze_sha256": [sha256_file(path) for path in gates],
        "official_test_accessed": True,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.time() - started,
    }
    atomic_json_dump(manifest_path, manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
