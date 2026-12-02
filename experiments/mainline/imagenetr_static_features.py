#!/usr/bin/env python3
"""Build protocol-bound ImageNet-R static Full-F7 prototype artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import clip
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

from mosaic_clip.data.datasets import get_dataset_for_gcl
from mosaic_clip.evidence.features import VisualPrototypeBank
from mosaic_clip.models.lora import paired_lora as lora_clip
from mosaic_clip.training.expert_training.source import seed_everything
from mosaic_clip.training.expert_training.trainer import require_cuda
from mosaic_clip.utils.artifacts import (
    atomic_json_dump,
    atomic_torch_save,
    sha256_file,
    sha256_json,
)


ROOT = Path(__file__).resolve().parents[2]


def tensor_sha256(value: torch.Tensor) -> str:
    contiguous = value.detach().cpu().contiguous()
    return hashlib.sha256(contiguous.numpy().tobytes()).hexdigest()


def resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def valid(output: Path, identity: dict) -> bool:
    manifest_path = output / "STATIC_FEATURE_MANIFEST.json"
    visual_path = output / "visual_prototypes.pt"
    text_path = output / "frozen_text_keys.pt"
    if not all(path.is_file() for path in (manifest_path, visual_path, text_path)):
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return (
        manifest.get("status") == "COMPLETE"
        and manifest.get("identity") == identity
        and manifest.get("official_test_accessed") is False
        and manifest.get("visual_prototypes_sha256") == sha256_file(visual_path)
        and manifest.get("frozen_text_keys_sha256") == sha256_file(text_path)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mainline/imagenet-r.yaml")
    parser.add_argument(
        "--protocol",
        default="artifacts/protocols/imagenetr_runtime_protocol.json",
    )
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    device = require_cuda(args.device)
    cfg = OmegaConf.load(resolve(args.config))
    if str(cfg.dataset).lower().replace("_", "-") != "imagenet-r":
        raise ValueError("static ImageNet-R artifact builder received another dataset")
    if str(cfg.imagenetr_development_role) != "official_train":
        raise ValueError("ImageNet-R training role must remain official_train")
    if str(cfg.imagenetr_benchmark_access_role) == "formal_evaluation":
        raise RuntimeError("static HPO artifact builder cannot use formal TEST role")
    protocol_path = resolve(args.protocol)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    rows = [row for row in protocol["seed_protocols"] if int(row["seed"]) == int(args.seed)]
    if len(rows) != 1:
        raise RuntimeError("runtime protocol lacks the requested development seed")
    protocol_row = rows[0]
    class_order = list(map(int, protocol_row["class_order"]))
    if len(class_order) != int(cfg.num_classes) or set(class_order) != set(range(int(cfg.num_classes))):
        raise RuntimeError("runtime class order differs from ImageNet-R class universe")
    split_path = resolve(cfg.artifacts.fit_val_split)
    split = torch.load(split_path, map_location="cpu", weights_only=False)
    split_identity = dict(split["manifest"][0])
    if split_identity.get("official_test_accessed") is not False:
        raise RuntimeError("HPO split reports official TEST access")
    fit_ids = torch.tensor(split["fit_indices"][0], dtype=torch.long)
    if len(fit_ids) != 21600 or len(fit_ids.unique()) != len(fit_ids):
        raise RuntimeError("ImageNet-R FIT membership differs")

    output = resolve(cfg.artifacts.shared_root)
    identity = {
        "dataset": "imagenet-r",
        "development_seed": int(args.seed),
        "protocol_identity_sha256": protocol["protocol_identity_sha256"],
        "runtime_protocol_sha256": sha256_file(protocol_path),
        "hpo_split_sha256": sha256_file(split_path),
        "class_order_sha256": protocol_row["class_order_sha256"],
        "prompt_template": str(cfg.prompt_template),
        "model_name": str(cfg.model_name),
        "clip_weight_sha256": str(cfg.clip_weight_sha256),
        "fit_rows": len(fit_ids),
    }
    if valid(output, identity):
        print(json.dumps({"status": "REUSED_VALID_COMPLETE", "output": str(output)}, indent=2))
        return
    if output.exists() and any(
        (output / name).exists()
        for name in ("visual_prototypes.pt", "frozen_text_keys.pt", "STATIC_FEATURE_MANIFEST.json")
    ):
        raise RuntimeError("partial or identity-mismatched ImageNet-R static artifact exists")
    output.mkdir(parents=True, exist_ok=True)

    seed_everything(int(args.seed))
    started = time.time()
    model, preprocess = lora_clip.load(
        str(cfg.model_name),
        device=device,
        jit=False,
        r=int(cfg.lora_rank),
        lora_mode=str(cfg.lora_mode),
    )
    model.eval()
    if not next(model.parameters()).is_cuda:
        raise RuntimeError("ImageNet-R static prototypes require CUDA")
    full_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    full_cfg.imagenetr_development_role = "official_train"
    dataset, class_names = get_dataset_for_gcl(
        full_cfg, is_train=True, clip_transform=preprocess
    )
    if len(dataset) != 24000 or len(class_names) != int(cfg.num_classes):
        raise RuntimeError("ImageNet-R development dataset identity differs")

    tokens = clip.tokenize(
        [str(cfg.prompt_template).format(class_names[class_id]) for class_id in class_order]
    ).to(device)
    with torch.inference_mode():
        text_prototypes = F.normalize(model.encode_text(tokens).float(), dim=-1).cpu()
    loader = DataLoader(
        Subset(dataset, fit_ids.tolist()),
        batch_size=int(cfg.feature.extraction_batch_size),
        shuffle=False,
        num_workers=int(cfg.num_workers),
        pin_memory=True,
    )
    image_parts = []
    label_parts = []
    observed_ids = []
    torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for images, labels, sample_ids in loader:
            image_parts.append(
                F.normalize(
                    model.encode_image(images.to(device, non_blocking=True)).float(),
                    dim=-1,
                ).cpu()
            )
            label_parts.append(labels.long().cpu())
            observed_ids.append(torch.as_tensor(sample_ids).long().cpu())
    if not torch.equal(torch.cat(observed_ids), fit_ids):
        raise RuntimeError("static prototype loader changed FIT sample order")
    bank = VisualPrototypeBank(class_order).fit(
        torch.cat(image_parts), torch.cat(label_parts)
    )
    visual_payload = bank.state_dict()
    text_payload = {
        "format": "mosaic_clip_imagenetr_frozen_text_keys_v1",
        "source": "FrozenReference.encode_text",
        "protocol_identity_sha256": protocol["protocol_identity_sha256"],
        "class_order": class_order,
        "prompt_template": str(cfg.prompt_template),
        "text_prototypes": text_prototypes,
        "tensor_sha256": tensor_sha256(text_prototypes),
        "dtype": str(text_prototypes.dtype),
        "shape": list(text_prototypes.shape),
        "requires_grad": False,
    }
    visual_path = output / "visual_prototypes.pt"
    text_path = output / "frozen_text_keys.pt"
    atomic_torch_save(visual_path, visual_payload)
    atomic_torch_save(text_path, text_payload)
    manifest = {
        "status": "COMPLETE",
        "identity": identity,
        "visual_prototypes_sha256": sha256_file(visual_path),
        "frozen_text_keys_sha256": sha256_file(text_path),
        "visual_tensor_sha256": tensor_sha256(visual_payload["prototypes"]),
        "text_tensor_sha256": tensor_sha256(text_prototypes),
        "fit_counts": list(map(int, visual_payload["fit_counts"].tolist())),
        "runtime_seconds": time.time() - started,
        "peak_memory_mib": torch.cuda.max_memory_allocated(device) / 1048576.0,
        "official_test_accessed": False,
        "benchmark_test_rows_accessed": 0,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json_dump(output / "STATIC_FEATURE_MANIFEST.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
