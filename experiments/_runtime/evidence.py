"""Dataset-dynamic Stable FVS reconstruction for the formal cache backend.

This is the 100/200-class generalization of the accepted Stable FVS V2
reconstructor.  It reads the same immutable primitive schema and changes no
normalization, prototype, masking, or deployment semantics.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from mosaic_clip.utils.artifacts import sha256_file, sha256_json


BACKEND_ID = "RECOMPOSABLE_STABLE_EVIDENCE_V2"
SCHEMA_ID = "MVCE-CFVS-V2"


def tensor_sha256(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _exposure(candidates: Sequence[int], classes: int) -> torch.Tensor:
    result = torch.zeros(int(classes), dtype=torch.bool)
    values = torch.tensor(list(map(int, candidates)), dtype=torch.long)
    if values.numel() == 0 or int(values.min()) < 0 or int(values.max()) >= int(classes):
        raise ValueError("invalid exposed-class list")
    result[values] = True
    return result


def _canonical_order(split: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
    key = split.long() * (int(sample.max()) + 2) + sample.long()
    return key.argsort(stable=True)


def load_prefix(memory_root: str | Path, session: int) -> dict[str, Any]:
    root = Path(memory_root)
    keys = (
        "sample_id", "class_id", "split_code", "arrival_step",
        "arrival_session", "stream_position", "frozen_cls",
        "normalized_frozen_image_embedding", "frozen_clip_class_logits",
    )
    parts = {key: [] for key in keys}
    shards = []
    seen: set[int] = set()
    for current in range(1, int(session) + 1):
        path = root / f"session_{current:02d}.pt"
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("memory_backend_id") != BACKEND_ID:
            raise RuntimeError(f"invalid cache_fvs backend: {path}")
        if bool(payload.get("official_test_accessed", True)):
            raise RuntimeError("training cache reports Official TEST access")
        ids = payload["sample_id"].long()
        if ids.numel() != ids.unique().numel() or any(int(value) in seen for value in ids):
            raise RuntimeError("cache_fvs prefix contains duplicate sample IDs")
        seen.update(map(int, ids.tolist()))
        for key in keys:
            parts[key].append(payload[key])
        shards.append({"session": current, "sha256": sha256_file(path)})
    result = {key: torch.cat(values) for key, values in parts.items()}
    order = _canonical_order(result["split_code"], result["sample_id"])
    for key in keys:
        result[key] = result[key].index_select(0, order).contiguous()
    result["canonical_order_sha256"] = sha256_json({
        "split_code": result["split_code"].tolist(),
        "sample_id": result["sample_id"].tolist(),
    })
    result["shards"] = shards
    return result


def visual_prototypes(
    image: torch.Tensor,
    labels: torch.Tensor,
    split: torch.Tensor,
    candidates: Sequence[int],
    classes: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    image = F.normalize(image.float(), dim=1)
    exposure = _exposure(candidates, classes)
    prototypes = torch.zeros((classes, image.shape[1]), dtype=torch.float32)
    counts = torch.zeros(classes, dtype=torch.long)
    for class_id in map(int, candidates):
        rows = split.eq(0) & labels.long().eq(class_id)
        counts[class_id] = int(rows.sum())
        if int(counts[class_id]) == 0:
            raise RuntimeError(f"exposed class {class_id} has no prefix FIT rows")
        prototypes[class_id] = F.normalize(image[rows].mean(0), dim=0)
    valid = exposure & counts.gt(0)
    return prototypes, counts, valid


@dataclass(frozen=True)
class ReconstructedEvidence:
    value: torch.Tensor
    valid: torch.Tensor
    frozen_clip_logits: torch.Tensor
    sample_id: torch.Tensor
    class_id: torch.Tensor
    split_code: torch.Tensor
    arrival_session: torch.Tensor
    exposure: torch.Tensor
    identity: Mapping[str, Any]


def reconstruct(
    prefix: Mapping[str, Any],
    *,
    candidates: Sequence[int],
    text_prototypes: torch.Tensor,
) -> ReconstructedEvidence:
    classes = int(text_prototypes.shape[0])
    if text_prototypes.shape[1] != 512:
        raise ValueError("Frozen CLIP text projection dimension differs")
    exposure = _exposure(candidates, classes)
    image = F.normalize(prefix["normalized_frozen_image_embedding"].float(), dim=1)
    text = F.normalize(text_prototypes.float(), dim=1)
    prototypes, counts, visual_valid = visual_prototypes(
        image, prefix["class_id"], prefix["split_code"], candidates, classes
    )
    visual = image @ prototypes.t()
    semantic = image @ text.t()
    visual[:, ~visual_valid] = 0.0
    semantic[:, ~exposure] = 0.0
    frozen = prefix["frozen_cls"].float()
    value = torch.cat((frozen, visual, semantic), dim=1).contiguous()
    valid = torch.cat((
        torch.ones_like(frozen, dtype=torch.bool),
        visual_valid[None, :].expand(len(image), -1),
        exposure[None, :].expand(len(image), -1),
    ), dim=1).contiguous()
    expected = 768 + 2 * classes
    if value.shape != (len(image), expected) or value.shape != valid.shape:
        raise RuntimeError("dynamic FVS evidence dimension differs")
    identity = {
        "memory_backend_id": BACKEND_ID,
        "schema_id": SCHEMA_ID,
        "blocks": ["F", "V", "S"],
        "classes": classes,
        "dimension": expected,
        "canonical_order_sha256": prefix["canonical_order_sha256"],
        "fit_visual_prototype_counts": counts.tolist(),
        "visual_prototype_sha256": tensor_sha256(prototypes),
        "semantic_prototype_sha256": tensor_sha256(text),
        "visual_coverage": float(visual_valid[exposure].float().mean()),
        "semantic_coverage": float(exposure[exposure].float().mean()),
        "visual_prototypes_fit_prefix_only": True,
        "val_or_test_rows_used_for_prototypes": 0,
    }
    identity["identity_sha256"] = sha256_json(identity)
    return ReconstructedEvidence(
        value=value,
        valid=valid,
        frozen_clip_logits=prefix["frozen_clip_class_logits"].float(),
        sample_id=prefix["sample_id"].long(),
        class_id=prefix["class_id"].long(),
        split_code=prefix["split_code"].to(torch.int8),
        arrival_session=prefix["arrival_session"].long(),
        exposure=exposure,
        identity=identity,
    )


def reconstruct_test(
    *,
    primitive: Mapping[str, Any],
    prefix: Mapping[str, Any],
    candidates: Sequence[int],
    test_ids: torch.Tensor,
    text_prototypes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    classes = int(text_prototypes.shape[0])
    exposure = _exposure(candidates, classes)
    train_image = F.normalize(prefix["normalized_frozen_image_embedding"].float(), dim=1)
    prototypes, counts, visual_valid = visual_prototypes(
        train_image, prefix["class_id"], prefix["split_code"], candidates, classes
    )
    image = F.normalize(
        primitive["normalized_frozen_image_embedding"].float().index_select(0, test_ids.long()),
        dim=1,
    )
    text = F.normalize(text_prototypes.float(), dim=1)
    visual = image @ prototypes.t()
    semantic = image @ text.t()
    visual[:, ~visual_valid] = 0.0
    semantic[:, ~exposure] = 0.0
    frozen = primitive["frozen_cls"].float().index_select(0, test_ids.long())
    value = torch.cat((frozen, visual, semantic), dim=1).contiguous()
    valid = torch.cat((
        torch.ones_like(frozen, dtype=torch.bool),
        visual_valid[None, :].expand(len(image), -1),
        exposure[None, :].expand(len(image), -1),
    ), dim=1).contiguous()
    identity = {
        "memory_backend_id": "cache_fvs",
        "schema_id": SCHEMA_ID,
        "blocks": ["F", "V", "S"],
        "classes": classes,
        "dimension": 768 + 2 * classes,
        "visual_prototype_sha256": tensor_sha256(prototypes),
        "semantic_prototype_sha256": tensor_sha256(text),
        "fit_visual_prototype_counts": counts.tolist(),
        "visual_coverage": float(visual_valid[exposure].float().mean()),
        "semantic_coverage": float(exposure[exposure].float().mean()),
        "test_rows_used_for_prototypes": 0,
    }
    identity["identity_sha256"] = sha256_json(identity)
    return value, valid, identity

