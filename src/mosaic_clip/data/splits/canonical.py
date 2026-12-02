"""Canonical FIT/VAL split and seed-specific Si-Blurry metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf

from mosaic_clip.data.datasets import get_dataset_for_gcl
from mosaic_clip.data.streams.online_dataset import OnlineIterDataset
from mosaic_clip.data.streams.si_blurry import OnlineSampler
from mosaic_clip.data.splits.exposure import ordered_exposed_classes
from mosaic_clip.training.expert_training.source import build_session_class_plan
from mosaic_clip.utils.artifacts import sha256_json


def load_fit_val_split(path: str | Path) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    shard = torch.load(Path(path), map_location="cpu", weights_only=False)
    fit = torch.tensor(shard["fit_indices"][0], dtype=torch.long)
    val = torch.tensor(shard["val_indices"][0], dtype=torch.long)
    identity = dict(shard["manifest"][0])
    if len(fit) != 35000 or len(val) != 7500 or len(torch.cat((fit, val)).unique()) != 42500:
        raise ValueError("canonical FIT/VAL rows differ")
    return fit, val, identity


def stream_metadata(cfg: Any, seed: int, protocol_path: str | Path) -> dict[str, Any]:
    protocol = json.loads(Path(protocol_path).read_text(encoding="utf-8"))
    rows = [row for row in protocol["seed_protocols"] if int(row["seed"]) == int(seed)]
    if len(rows) != 1:
        raise ValueError(f"unified protocol lacks seed {seed}")
    expected = rows[0]
    dataset_name = str(cfg.dataset).lower().replace("_", "-")
    if dataset_name in {"imagenet-r", "imagenetr"}:
        full_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        full_cfg.imagenetr_development_role = "official_train"
        dataset, _names = get_dataset_for_gcl(
            full_cfg, is_train=True, clip_transform=None
        )
        split_path = Path(str(cfg.artifacts.fit_val_split))
        if not split_path.is_absolute():
            split_path = Path(__file__).resolve().parents[4] / split_path
        shard = torch.load(split_path, map_location="cpu", weights_only=False)
        identity = dict(shard["manifest"][0])
        if identity.get("official_test_accessed") is not False:
            raise ValueError("ImageNet-R HPO split reports benchmark TEST access")
        fit_ids = list(map(int, shard["fit_indices"][0]))
        plan = [list(map(int, values)) for values in expected["session_plan"]]
        all_order = list(map(int, expected["class_order"]))
        stream_order = [list(map(int, values)) for values in expected["stream_order"]]
        if sha256_json(plan) != expected["session_plan_sha256"]:
            raise ValueError("ImageNet-R session plan differs from frozen protocol")
        if sha256_json(stream_order) != expected["stream_order_sha256"]:
            raise ValueError("ImageNet-R stream order differs from frozen protocol")
        if sha256_json(all_order) != expected["class_order_sha256"]:
            raise ValueError("ImageNet-R class order differs from frozen protocol")
        session = torch.full((len(dataset),), -1, dtype=torch.long)
        stream_position = torch.full((len(dataset),), -1, dtype=torch.long)
        cursor = 0
        progress = []
        seen = []
        for session_id, values in enumerate(stream_order):
            ids = torch.tensor(values, dtype=torch.long)
            session.index_fill_(0, ids, session_id)
            stream_position.index_copy_(
                0, ids, torch.arange(cursor, cursor + len(ids))
            )
            seen.extend(values)
            cursor += len(values)
            progress.append(cursor)
            if sha256_json(values) != expected["sessions"][session_id]["stream_sample_ids_sha256"]:
                raise ValueError("ImageNet-R session sample IDs differ from frozen protocol")
        if len(seen) != len(fit_ids) or len(set(seen)) != len(seen):
            raise ValueError("ImageNet-R FIT stream is not a sample-ID bijection")
        if set(seen) != set(fit_ids):
            raise ValueError("ImageNet-R FIT stream membership differs from frozen split")
        if set(all_order) != set(range(int(cfg.num_classes))):
            raise ValueError("ImageNet-R class order differs from configured universe")
        return {
            "sample_id": torch.arange(len(dataset)),
            "label": torch.tensor(dataset.targets, dtype=torch.long),
            "session": session,
            "stream_position": stream_position,
            "stream_progress": progress,
            "plan": plan,
            "all_order": all_order,
            "expected": expected,
            "split_identity": identity,
        }
    dataset, _names = get_dataset_for_gcl(cfg, is_train=True, clip_transform=None)
    online = OnlineIterDataset(dataset, iteration=1)
    sampler = OnlineSampler(
        online,
        num_tasks=int(cfg.gcl_sessions),
        m=int(cfg.gcl_blurry_ratio),
        n=int(cfg.gcl_disjoint_ratio),
        rnd_seed=int(seed),
        cur_iter=0,
        varing_NM=False,
    )
    plan = build_session_class_plan(sampler, int(cfg.gcl_sessions))
    all_order = ordered_exposed_classes(plan, int(cfg.gcl_sessions) - 1)
    stream_order = [list(map(int, values)) for values in sampler.indices]
    if sha256_json(plan) != expected["session_plan_sha256"]:
        raise ValueError("session plan differs from frozen protocol")
    if sha256_json(stream_order) != expected["stream_order_sha256"]:
        raise ValueError("stream order differs from frozen protocol")
    if list(map(int, all_order)) != list(map(int, expected["class_order"])):
        raise ValueError("class order differs from frozen protocol")
    session = torch.empty(50000, dtype=torch.long)
    stream_position = torch.empty(50000, dtype=torch.long)
    cursor = 0
    seen = []
    for session_id, values in enumerate(stream_order):
        ids = torch.tensor(values, dtype=torch.long)
        session.index_fill_(0, ids, session_id)
        stream_position.index_copy_(0, ids, torch.arange(cursor, cursor + len(ids)))
        seen.extend(values)
        cursor += len(values)
        if sha256_json(values) != expected["sessions"][session_id]["stream_sample_ids_sha256"]:
            raise ValueError("session sample IDs differ from frozen protocol")
    if cursor != 50000 or len(set(seen)) != 50000:
        raise ValueError("stream is not a 50k sample-ID bijection")
    return {
        "sample_id": torch.arange(50000),
        "label": torch.tensor(dataset.targets, dtype=torch.long),
        "session": session,
        "stream_position": stream_position,
        "plan": plan,
        "all_order": list(map(int, all_order)),
        "expected": expected,
    }

