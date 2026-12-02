#!/usr/bin/env python3
"""Build the shared frozen-CLIP Official TEST primitive after configuration freeze."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from mosaic_clip.data.datasets import get_dataset_for_gcl
from mosaic_clip.evidence.features import CLS12Capture
from mosaic_clip.models.lora import paired_lora as lora_clip
from mosaic_clip.training.expert_training.source import FrozenReference, seed_everything
from mosaic_clip.training.expert_training.trainer import require_cuda
from mosaic_clip.utils.artifacts import (
    atomic_json_dump,
    atomic_torch_save,
    sha256_file,
    sha256_json,
)
from experiments._runtime.evidence import BACKEND_ID, SCHEMA_ID, tensor_sha256


ROOT = Path(__file__).resolve().parents[2]
FORMAL_SEEDS = [0, 1, 2, 42, 3407]


def resolve(path: str | Path) -> Path:
    value = Path(path)
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()


def _read_gates(paths: list[str]) -> tuple[list[Path], list[dict[str, Any]]]:
    gates = [resolve(path) for path in paths]
    if not gates:
        raise RuntimeError("at least one immutable configuration freeze gate is required")
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in gates]
    for path, payload in zip(gates, payloads):
        if (
            payload.get("status") != "CONFIG_FROZEN_BEFORE_TEST"
            or payload.get("configuration_frozen_before_test") is not True
            or payload.get("official_test_accessed") is not False
            or payload.get("test_used_for_selection") is not False
            or payload.get("formal_seeds") != FORMAL_SEEDS
        ):
            raise RuntimeError(f"invalid pre-TEST configuration freeze gate: {path}")
    return gates, payloads


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--freeze-gate", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    # This gate is intentionally first: no CUDA setup, dataset construction, or TEST read precedes it.
    gates, gate_payloads = _read_gates(args.freeze_gate)
    config_path = resolve(args.config)
    cfg = OmegaConf.load(config_path)
    if args.data_root:
        cfg.dataset_root = str(Path(args.data_root).expanduser().resolve())
    dataset_name = str(cfg.dataset).lower().replace("_", "-")
    dataset_name = "imagenet-r" if dataset_name in {"imagenet-r", "imagenetr"} else dataset_name
    if dataset_name not in {"cifar100", "imagenet-r"}:
        raise ValueError(f"unsupported release dataset: {cfg.dataset!r}")
    if any(str(payload.get("dataset")) != dataset_name for payload in gate_payloads):
        raise RuntimeError("freeze-gate dataset differs from the Official TEST config")
    if dataset_name == "imagenet-r":
        cfg.imagenetr_development_role = "official_train"
        cfg.imagenetr_benchmark_access_role = "formal_evaluation"

    output = resolve(args.output)
    manifest_path = output.with_suffix(".manifest.json")
    if output.is_file() and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("status") == "COMPLETE"
            and manifest.get("cache_sha256") == sha256_file(output)
            and manifest.get("configuration_frozen") is True
        ):
            print(json.dumps({"status": "REUSED_VALID_COMPLETE", "output": str(output)}))
            return
        raise RuntimeError("partial or identity-mismatched Official TEST primitive exists")
    if output.exists() or manifest_path.exists():
        raise RuntimeError("partial Official TEST primitive exists; refusing overwrite")

    device = require_cuda(args.device)
    seed_everything(0)
    model, preprocess = lora_clip.load(
        str(cfg.model_name),
        device=device,
        jit=False,
        r=int(cfg.lora_rank),
        lora_mode=str(cfg.lora_mode),
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    frozen = FrozenReference(model)
    dataset, class_names = get_dataset_for_gcl(cfg, is_train=False, clip_transform=preprocess)
    expected_rows = 10000 if dataset_name == "cifar100" else 6000
    classes = int(cfg.num_classes)
    if len(dataset) != expected_rows or len(class_names) != classes:
        raise RuntimeError("Official TEST dataset identity differs")
    class_order = list(range(classes))
    tokens = lora_clip.tokenize(
        [str(cfg.prompt_template).format(class_names[class_id]) for class_id in class_order]
    ).to(device)
    text = F.normalize(frozen.encode_text(tokens).float(), dim=1)
    scale = float(model.logit_scale.detach().exp().cpu())
    loader = DataLoader(
        dataset,
        batch_size=int(cfg.feature.extraction_batch_size),
        shuffle=False,
        num_workers=int(cfg.num_workers),
        pin_memory=True,
    )
    parts = {key: [] for key in (
        "sample_id",
        "class_id",
        "frozen_cls",
        "normalized_frozen_image_embedding",
        "frozen_clip_class_logits",
    )}
    started = time.time()
    for images, labels, sample_ids in loader:
        images = images.to(device, non_blocking=True)
        with CLS12Capture(model.visual) as capture:
            projected = frozen.encode_image(images).float()
            frozen_cls = capture.pop().float()
        projected = F.normalize(projected, dim=1)
        parts["sample_id"].append(torch.as_tensor(sample_ids).long().cpu())
        parts["class_id"].append(labels.long().cpu())
        parts["frozen_cls"].append(frozen_cls.cpu())
        parts["normalized_frozen_image_embedding"].append(projected.cpu())
        parts["frozen_clip_class_logits"].append((scale * projected @ text.t()).cpu())
    payload = {key: torch.cat(value).contiguous() for key, value in parts.items()}
    if not torch.equal(payload["sample_id"], torch.arange(expected_rows)):
        raise RuntimeError("Official TEST sample order differs from the canonical dataset order")
    payload.update({
        "format": "mosaic_clip_release_official_test_primitive_v1",
        "memory_backend_id": BACKEND_ID,
        "schema_id": SCHEMA_ID,
        "dataset": dataset_name,
        "evaluation_split": "OFFICIAL_TEST",
        "configuration_frozen": True,
        "configuration_freeze_sha256": [sha256_file(path) for path in gates],
        "formal_seeds": FORMAL_SEEDS,
        "official_test_accessed": True,
        "official_test_access_count": 1,
        "test_used_for_selection": False,
        "class_order": class_order,
        "text_prototype_sha256": tensor_sha256(text.cpu()),
        "raw_image_reads": expected_rows,
        "frozen_clip_forward_batches": len(loader),
        "expert_forward_batches": 0,
        "stores_raw_images": False,
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(output, payload)
    manifest = {
        "status": "COMPLETE",
        "format": "mosaic_clip_release_official_test_primitive_manifest_v1",
        "dataset": dataset_name,
        "evaluation_split": "OFFICIAL_TEST",
        "rows": expected_rows,
        "unique_sample_count": int(payload["sample_id"].unique().numel()),
        "duplicate_sample_count": int(expected_rows - payload["sample_id"].unique().numel()),
        "cache": str(output),
        "cache_sha256": sha256_file(output),
        "configuration_sha256": sha256_file(config_path),
        "configuration_freeze_sha256": [sha256_file(path) for path in gates],
        "formal_seeds": FORMAL_SEEDS,
        "raw_test_access_count": 1,
        "official_test_accessed": True,
        "configuration_frozen": True,
        "test_used_for_selection": False,
        "elapsed_seconds": time.time() - started,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest["identity"] = sha256_json({
        key: manifest[key]
        for key in (
            "dataset", "rows", "cache_sha256", "configuration_sha256",
            "configuration_freeze_sha256", "formal_seeds",
        )
    })
    atomic_json_dump(manifest_path, manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
