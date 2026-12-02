#!/usr/bin/env python3
"""Build immutable FIT/VAL Stable-FVS primitives without Official TEST access."""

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
from torch.utils.data import DataLoader, Subset

from mosaic_clip.data.datasets import get_dataset_for_gcl
from mosaic_clip.data.splits.canonical import stream_metadata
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
FORMAL_SEEDS = (0, 1, 2, 42, 3407)


def resolve(path: str | Path) -> Path:
    value = Path(path)
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()


def _complete(output: Path) -> dict[str, Any] | None:
    manifest_path = output / "manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "COMPLETE" or manifest.get("official_test_accessed") is not False:
        return None
    text_path = output / "frozen_text_keys.pt"
    if not text_path.is_file() or manifest.get("frozen_text_keys_sha256") != sha256_file(text_path):
        return None
    for row in manifest.get("sessions", []):
        path = output / str(row["file"])
        if not path.is_file() or row.get("sha256") != sha256_file(path):
            return None
    if [int(row["session"]) for row in manifest.get("sessions", [])] != list(range(1, 11)):
        return None
    return manifest


def _split_schedule(
    dataset_name: str,
    split: dict[str, Any],
    metadata: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = len(metadata["sample_id"])
    if dataset_name == "cifar100":
        if rows != 50000:
            raise RuntimeError("CIFAR-100 development identity must contain 50,000 rows")
        split_code = torch.as_tensor(split["split_code"], dtype=torch.int8)
        accepted = split_code.lt(2)
        arrival_session = metadata["session"].long() + 1
        stream_position = metadata["stream_position"].long()
        if int(accepted.sum()) != 42500:
            raise RuntimeError("CIFAR-100 FIT/VAL identity must contain 42,500 rows")
    else:
        if rows != 24000:
            raise RuntimeError("ImageNet-R development identity must contain 24,000 rows")
        fit = torch.tensor(split["fit_indices"][0], dtype=torch.long)
        val = torch.tensor(split["val_indices"][0], dtype=torch.long)
        if len(fit) != 21600 or len(val) != 2400 or len(torch.cat((fit, val)).unique()) != rows:
            raise RuntimeError("ImageNet-R FIT/VAL identity differs from the frozen 90/10 split")
        split_code = torch.ones(rows, dtype=torch.int8)
        split_code[fit] = 0
        accepted = torch.ones(rows, dtype=torch.bool)
        arrival_session = torch.as_tensor(split["fit_session"], dtype=torch.long) + 1
        first_exposure = torch.as_tensor(split["val_first_exposure"], dtype=torch.long) + 1
        arrival_session[val] = first_exposure
        stream_position = metadata["stream_position"].long().clone()
        stream_position[val] = torch.arange(len(fit), rows, dtype=torch.long)
    if bool((arrival_session[accepted] < 1).any()) or bool((arrival_session[accepted] > 10).any()):
        raise RuntimeError("FIT/VAL arrival session lies outside 1..10")
    if int(stream_position[accepted].unique().numel()) != int(accepted.sum()):
        raise RuntimeError("FIT/VAL stream positions are not unique")
    return accepted, split_code, arrival_session, stream_position


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if int(args.seed) not in FORMAL_SEEDS:
        raise RuntimeError(f"release experiment seed must be one of {FORMAL_SEEDS}")
    output = resolve(args.output)
    prior = _complete(output)
    if prior is not None:
        if int(prior.get("seed", -1)) != int(args.seed):
            raise RuntimeError("completed development memory belongs to another seed")
        print(json.dumps({"status": "REUSED_VALID_COMPLETE", "output": str(output)}))
        return
    if output.exists() and any(output.iterdir()):
        raise RuntimeError("partial or identity-mismatched development memory exists; refusing overwrite")

    config_path = resolve(args.config)
    protocol_path = resolve(args.protocol)
    split_path = resolve(args.split)
    cfg = OmegaConf.load(config_path)
    if args.data_root:
        cfg.dataset_root = str(Path(args.data_root).expanduser().resolve())
    dataset_name = str(cfg.dataset).lower().replace("_", "-")
    dataset_name = "imagenet-r" if dataset_name in {"imagenet-r", "imagenetr"} else dataset_name
    if dataset_name not in {"cifar100", "imagenet-r"}:
        raise ValueError(f"unsupported release dataset: {cfg.dataset!r}")
    cfg.artifacts.unified_protocol = str(protocol_path)
    cfg.artifacts.fit_val_split = str(split_path)
    if dataset_name == "imagenet-r":
        cfg.imagenetr_development_role = "official_train"
        if str(cfg.imagenetr_benchmark_access_role) == "formal_evaluation":
            raise RuntimeError("development memory cannot enable Official TEST access")

    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("official_test_accessed", False) is not False:
        raise RuntimeError("development protocol reports Official TEST access")
    rows = [row for row in protocol["seed_protocols"] if int(row["seed"]) == int(args.seed)]
    if len(rows) != 1:
        raise RuntimeError("runtime protocol lacks a unique requested seed")
    protocol_row = rows[0]
    split = torch.load(split_path, map_location="cpu", weights_only=False)
    split_identity = dict(split["manifest"][0])
    if split_identity.get("official_test_accessed") is not False:
        raise RuntimeError("FIT/VAL split reports Official TEST access")

    metadata = stream_metadata(cfg, int(args.seed), protocol_path)
    accepted, split_code, arrival_session, stream_position = _split_schedule(
        dataset_name, split, metadata
    )
    class_order = list(range(int(cfg.num_classes)))
    if set(map(int, protocol_row["class_order"])) != set(class_order):
        raise RuntimeError("protocol class order differs from the configured class universe")

    device = require_cuda(args.device)
    seed_everything(int(args.seed))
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
    dataset, class_names = get_dataset_for_gcl(cfg, is_train=True, clip_transform=preprocess)
    if len(dataset) != len(metadata["sample_id"]) or len(class_names) != int(cfg.num_classes):
        raise RuntimeError("development dataset identity differs")
    labels = torch.tensor(dataset.targets, dtype=torch.long)
    if not torch.equal(labels, metadata["label"].long()):
        raise RuntimeError("dataset labels differ from the frozen runtime protocol")

    tokens = lora_clip.tokenize(
        [str(cfg.prompt_template).format(class_names[class_id]) for class_id in class_order]
    ).to(device)
    text = F.normalize(frozen.encode_text(tokens).float(), dim=1).cpu()
    scale = float(model.logit_scale.detach().exp().cpu())
    text_payload = {
        "format": "mosaic_clip_release_frozen_text_keys_v1",
        "dataset": dataset_name,
        "seed": int(args.seed),
        "class_order": class_order,
        "prompt_template": str(cfg.prompt_template),
        "model_name": str(cfg.model_name),
        "clip_weight_sha256": str(cfg.clip_weight_sha256),
        "text_prototypes": text,
        "logit_scale": scale,
        "tensor_sha256": tensor_sha256(text),
        "official_test_accessed": False,
    }
    output.mkdir(parents=True, exist_ok=True)
    text_path = output / "frozen_text_keys.pt"
    atomic_torch_save(text_path, text_payload)

    sessions: list[dict[str, Any]] = []
    started = time.time()
    encoded_rows = 0
    batches = 0
    text_device = text.to(device)
    batch_size = int(cfg.feature.extraction_batch_size)
    for session in range(1, 11):
        selected = torch.where(accepted & arrival_session.eq(session))[0]
        selected = selected[stream_position.index_select(0, selected).argsort(stable=True)]
        loader = DataLoader(
            Subset(dataset, selected.tolist()),
            batch_size=batch_size,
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
        for images, batch_labels, sample_ids in loader:
            images = images.to(device, non_blocking=True)
            with CLS12Capture(model.visual) as capture:
                projected = frozen.encode_image(images).float()
                frozen_cls = capture.pop().float()
            projected = F.normalize(projected, dim=1)
            parts["sample_id"].append(torch.as_tensor(sample_ids).long().cpu())
            parts["class_id"].append(batch_labels.long().cpu())
            parts["frozen_cls"].append(frozen_cls.cpu())
            parts["normalized_frozen_image_embedding"].append(projected.cpu())
            parts["frozen_clip_class_logits"].append((scale * projected @ text_device.t()).cpu())
            batches += 1
        payload = {key: torch.cat(value).contiguous() for key, value in parts.items()}
        if not torch.equal(payload["sample_id"], selected):
            raise RuntimeError(f"session {session} loader changed the frozen sample order")
        payload.update({
            "format": "mosaic_clip_release_stable_primitive_session_v1",
            "memory_backend_id": BACKEND_ID,
            "schema_id": SCHEMA_ID,
            "dataset": dataset_name,
            "seed": int(args.seed),
            "session": session,
            "split_names": {0: "FIT", 1: "VAL"},
            "split_code": split_code.index_select(0, selected),
            "arrival_step": stream_position.index_select(0, selected) + 1,
            "arrival_session": arrival_session.index_select(0, selected),
            "stream_position": stream_position.index_select(0, selected),
            "class_order": class_order,
            "protocol_sha256": sha256_file(protocol_path),
            "split_sha256": sha256_file(split_path),
            "dynamic_expert_forwards": 0,
            "stores_raw_images": False,
            "official_test_accessed": False,
        })
        destination = output / f"session_{session:02d}.pt"
        atomic_torch_save(destination, payload)
        sessions.append({
            "session": session,
            "file": destination.name,
            "rows": len(selected),
            "fit_rows": int(payload["split_code"].eq(0).sum()),
            "val_rows": int(payload["split_code"].eq(1).sum()),
            "sha256": sha256_file(destination),
        })
        encoded_rows += len(selected)
    if encoded_rows != int(accepted.sum()):
        raise RuntimeError("development-memory row conservation failed")

    manifest = {
        "status": "COMPLETE",
        "format": "mosaic_clip_release_development_memory_manifest_v1",
        "memory_backend_id": BACKEND_ID,
        "schema_id": SCHEMA_ID,
        "dataset": dataset_name,
        "seed": int(args.seed),
        "formal_seed_registry": list(FORMAL_SEEDS),
        "configuration_sha256": sha256_file(config_path),
        "protocol_sha256": sha256_file(protocol_path),
        "split_sha256": sha256_file(split_path),
        "protocol_class_order_sha256": protocol_row["class_order_sha256"],
        "frozen_text_keys": text_path.name,
        "frozen_text_keys_sha256": sha256_file(text_path),
        "sessions": sessions,
        "rows": encoded_rows,
        "fit_rows": sum(row["fit_rows"] for row in sessions),
        "val_rows": sum(row["val_rows"] for row in sessions),
        "audit_rows_encoded": 0,
        "raw_image_reads": encoded_rows,
        "frozen_clip_forward_batches": batches,
        "expert_forward_batches": 0,
        "official_test_accessed": False,
        "test_used_for_selection": False,
        "elapsed_seconds": time.time() - started,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest["identity"] = sha256_json({
        key: manifest[key]
        for key in (
            "dataset", "seed", "configuration_sha256", "protocol_sha256",
            "split_sha256", "frozen_text_keys_sha256", "sessions",
        )
    })
    atomic_json_dump(output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
