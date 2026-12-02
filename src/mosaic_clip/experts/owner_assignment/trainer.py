"""XM-CD50 causal class-to-owner assignment trainer.

Extracted from the accepted P5 ``exp2p_partition_pareto_audit.py`` setup and
training loop.  TEST diagnostics and comparison variants are not
part of this public mainline entry point.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import clip
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import nn
from torch.func import functional_call
from torch.utils.data import DataLoader

from mosaic_clip.data.datasets import get_dataset_for_gcl
from mosaic_clip.data.streams.online_dataset import OnlineIterDataset
from mosaic_clip.data.streams.si_blurry import OnlineSampler
from mosaic_clip.experts.paired_experts.core import labels_to_candidate_positions
from mosaic_clip.models.lora import paired_lora as lora_clip
from mosaic_clip.training.expert_training.source import build_session_class_plan, seed_everything
from mosaic_clip.training.expert_training.trainer import _optimizer, _scheduler, require_cuda
from mosaic_clip.utils.artifacts import atomic_json_dump, atomic_torch_save

from .balanced_owner import load_owner_map
from .online_partition import OnlinePartition
from .protocol_aligned import ProtocolAlignedExpertModel, ordered_exposed_classes
from .signals import FrozenPartitionState


def owner_hash(owner: dict[int, int]) -> str:
    value = {str(key): int(item) for key, item in sorted(owner.items())}
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


class _Image(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.clip = clip_model

    def forward(self, value):
        return self.clip.encode_image(value)


class _Text(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.clip = clip_model

    def forward(self, value):
        return self.clip.encode_text(value)


class FrozenReference:
    def __init__(self, clip_model):
        self.clip = clip_model

    @torch.no_grad()
    def encode_image(self, images):
        return F.normalize(self.clip.encode_image(images).float(), dim=-1).detach()

    @torch.no_grad()
    def encode_text(self, tokens):
        return F.normalize(self.clip.encode_text(tokens).float(), dim=-1).detach()


@torch.no_grad()
def prepare_delayed_loss(
    model, images, labels, candidates, source_owner, frozen_image, frozen_text
):
    tokens = model.candidate_tokens(candidates)
    local = labels_to_candidate_positions(labels, candidates)
    candidate_ids = torch.tensor(candidates, device=labels.device)
    candidate_owner = model.class_owner.index_select(0, candidate_ids)
    present = sorted(int(value) for value in source_owner.unique().tolist() if int(value) >= 0)
    image_indices = {}
    routed_image = frozen_image.clone()
    routed_text = frozen_text.clone()
    for expert_id in present:
        indices = torch.nonzero(source_owner == expert_id, as_tuple=False).flatten()
        image_indices[expert_id] = indices
        value = F.normalize(model._encode_image(images.index_select(0, indices), expert_id), dim=-1)
        routed_image.index_copy_(0, indices, value)
        text = F.normalize(model._encode_text(tokens, expert_id), dim=-1)
        rows = torch.nonzero(candidate_owner == expert_id, as_tuple=False).flatten()
        if rows.numel():
            routed_text.index_copy_(0, rows, text.index_select(0, rows))
    return {
        "images": images,
        "tokens": tokens,
        "local_labels": local,
        "candidate_owner": candidate_owner,
        "present": present,
        "image_indices": image_indices,
        "routed_image_detached": routed_image.detach(),
        "routed_text_detached": routed_text.detach(),
    }


def setup_owner_assignment(cfg, seed: int, device: torch.device):
    seed_everything(seed)
    clip_model, preprocess = lora_clip.load(
        str(cfg.model_name),
        device=device,
        jit=False,
        r=int(cfg.lora_rank),
        lora_mode=str(cfg.lora_mode),
    )
    if not next(clip_model.parameters()).is_cuda:
        raise AssertionError("real CLIP must be CUDA")
    train, names = get_dataset_for_gcl(cfg, is_train=True, clip_transform=preprocess)
    online_train = OnlineIterDataset(train, iteration=1)
    sampler = OnlineSampler(
        online_train,
        num_tasks=int(cfg.gcl_sessions),
        m=int(cfg.gcl_blurry_ratio),
        n=int(cfg.gcl_disjoint_ratio),
        rnd_seed=seed,
        cur_iter=0,
        varing_NM=False,
        preserve_blurry_remainder=bool(
            getattr(cfg, "gcl_preserve_blurry_remainder", False)
        ),
    )
    plan = build_session_class_plan(sampler, int(cfg.gcl_sessions))
    all_order = ordered_exposed_classes(plan, int(cfg.gcl_sessions) - 1)
    num_classes = int(cfg.num_classes)
    num_experts = int(cfg.num_experts)
    if set(all_order) != set(range(num_classes)):
        raise RuntimeError("canonical stream does not expose the configured class universe")
    tokens = clip.tokenize(
        [str(cfg.prompt_template).format(names[class_id]) for class_id in all_order]
    ).to(device)
    model = ProtocolAlignedExpertModel(
        clip_model,
        tokens,
        all_order,
        {class_id: 0 for class_id in range(num_classes)},
        "paired_vision_text_experts_clip_pair",
        num_experts,
    ).to(device)
    model.class_owner.fill_(-1)
    frozen = FrozenReference(model.clip)
    state = FrozenPartitionState(num_classes=num_classes)
    external = load_owner_map(cfg.owner_map_source) if str(cfg.partition) == "P0_external_balanced" else None
    partition = OnlinePartition(
        str(cfg.partition),
        state,
        external,
        num_experts=num_experts,
        capacity=int(cfg.expert_capacity),
        maturity=int(cfg.maturity_threshold),
        eta_load=float(cfg.eta_load),
        mixing_weight=(
            float(cfg.partition_mixing_weight)
            if cfg.get("partition_mixing_weight", None) is not None
            else None
        ),
        num_classes=num_classes,
    )
    return model, frozen, state, partition, online_train, sampler, plan, all_order


def train_owner_session(
    model,
    frozen,
    state,
    partition,
    loader,
    candidates: Sequence[int],
    cfg,
    session_id: int,
    global_step: int,
):
    model.train()
    total = max(int(cfg.session_epochs) * len(loader), 1)
    optimizers = [_optimizer(model.trainable_parameters_for(expert), cfg) for expert in range(model.num_experts)]
    schedulers = [_scheduler(optimizer, total, cfg) for optimizer in optimizers]
    stream = active = updates = batches = unknown = 0
    loss_sum = 0.0
    skipped_by_class = np.zeros(model.num_classes, dtype=np.int64)
    active_by_expert = np.zeros(model.num_experts, dtype=np.int64)
    candidate = set(candidates)
    tokens = model.candidate_tokens(candidates)
    with torch.no_grad():
        frozen_text = frozen.encode_text(tokens)
        state.expose_text(candidates, frozen_text)
    max_batches = int(getattr(cfg, "max_train_batches", 0) or 0)
    for _epoch in range(int(cfg.session_epochs)):
        for images, labels, _ids in loader:
            images = images.to(cfg.device, non_blocking=True)
            labels = labels.to(cfg.device, non_blocking=True).long()
            batches += 1
            stream += labels.numel()
            valid = torch.tensor(
                [int(value) in candidate for value in labels.cpu().tolist()],
                device=labels.device,
            )
            if not valid.any():
                unknown += labels.numel()
                continue
            images, labels = images[valid], labels[valid]
            with torch.no_grad():
                frozen_image = frozen.encode_image(images)
                probability = (
                    model.clip.logit_scale.detach().exp() * frozen_image @ frozen_text.t()
                ).softmax(-1)
                source_owner = torch.full_like(labels, -1)
                for row, class_value in enumerate(labels.tolist()):
                    class_id = int(class_value)
                    state.update_one(class_id, frozen_image[row], probability[row], candidates)
                    owner = partition.maybe_commit(
                        class_id, session=session_id, stream_step=global_step
                    )
                    if owner >= 0:
                        source_owner[row] = owner
                    else:
                        skipped_by_class[class_id] += 1
                    global_step += 1
                for class_id, owner in partition.owner.items():
                    model.class_owner[class_id] = owner
                prepared = prepare_delayed_loss(
                    model,
                    images,
                    labels,
                    candidates,
                    source_owner,
                    frozen_image,
                    frozen_text,
                )
            for expert_id in prepared["present"]:
                before = {
                    other: tuple(int(parameter._version) for parameter in model.trainable_parameters_for(other))
                    for other in range(model.num_experts)
                    if other != expert_id
                }
                optimizers[expert_id].zero_grad(set_to_none=True)
                loss, anchors = model.prepared_owner_group_clip_pair_loss(prepared, expert_id)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.trainable_parameters_for(expert_id), float(cfg.grad_clip_norm)
                )
                optimizers[expert_id].step()
                if schedulers[expert_id] is not None:
                    schedulers[expert_id].step()
                if any(
                    tuple(int(parameter._version) for parameter in model.trainable_parameters_for(other))
                    != version
                    for other, version in before.items()
                ):
                    raise AssertionError("inactive expert mutated")
                count = anchors.numel()
                partition.add_sample_load(expert_id, count)
                active_by_expert[expert_id] += count
                active += count
                updates += 1
                loss_sum += float(loss.detach()) * count
            if max_batches and batches >= max_batches:
                break
        if max_batches and batches >= max_batches:
            break
    before = len(partition.commit_records)
    partition.force_exposed(candidates, session=session_id, stream_step=global_step)
    for class_id, owner in partition.owner.items():
        model.class_owner[class_id] = owner
    return {
        "stream_samples": stream,
        "active_samples": active,
        "unknown_samples": unknown,
        "maturing_skipped_samples": int(skipped_by_class.sum()),
        "skipped_by_class": skipped_by_class,
        "active_by_expert": active_by_expert,
        "optimizer_updates": updates,
        "mean_loss": loss_sum / max(active, 1),
        "forced_commits": sum(
            int(record["forced_commit"]) for record in partition.commit_records[before:]
        ),
        "optimizers": optimizers,
        "schedulers": schedulers,
        "global_step": global_step,
    }


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train_owner_assignment(cfg, *, seed: int, device: str, output: str | Path) -> dict[str, Any]:
    """Train and freeze one seed-specific P5/XM-CD50 owner map."""

    device_value = require_cuda(device)
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    cfg.seed = int(seed)
    cfg.device = str(device_value)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, output / "resolved_config.yaml")
    (model, frozen, state, partition, dataset, sampler, plan, _order) = (
        setup_owner_assignment(cfg, seed, device_value)
    )
    global_step = 0
    sessions = []
    for session_id in range(int(cfg.gcl_sessions)):
        sampler.set_task(session_id)
        candidates = ordered_exposed_classes(plan, session_id)
        loader = DataLoader(
            dataset,
            batch_size=int(cfg.train_batch_size),
            sampler=sampler,
            num_workers=int(cfg.num_workers),
            pin_memory=True,
        )
        row = train_owner_session(
            model,
            frozen,
            state,
            partition,
            loader,
            candidates,
            cfg,
            session_id,
            global_step,
        )
        global_step = int(row.pop("global_step"))
        row.pop("optimizers")
        row.pop("schedulers")
        sessions.append({
            "session": session_id + 1,
            "stream_samples": int(row["stream_samples"]),
            "active_samples": int(row["active_samples"]),
            "optimizer_updates": int(row["optimizer_updates"]),
            "forced_commits": int(row["forced_commits"]),
            "committed_classes": len(partition.owner),
        })
    partition.validate_final()
    owner = {int(key): int(value) for key, value in partition.owner.items()}
    payload = {
        "variant": str(cfg.partition),
        "mixing_weight": (None if partition.definition["lambda"] is None else float(partition.definition["lambda"])),
        "seed": int(seed),
        "class_to_owner": {str(key): value for key, value in sorted(owner.items())},
        "owner_map_hash": owner_hash(owner),
        "official_test_rows_read": 0,
        "official_test_dataset_constructed": False,
    }
    atomic_json_dump(output / "owner_map.json", payload)
    _write_csv(output / "commit_records.csv", partition.commit_records)
    atomic_torch_save(
        output / "partition_checkpoint.pt",
        {
            "format": "mosaic_clip_owner_assignment_v1",
            "variant": str(cfg.partition),
            "mixing_weight": (None if partition.definition["lambda"] is None else float(partition.definition["lambda"])),
            "seed": int(seed),
            "owner_map": owner,
            "partition_state": partition.state_dict(),
        },
    )
    report = {
        "status": "OWNER_ASSIGNMENT_COMPLETE",
        "seed": int(seed),
        "owner_map_hash": owner_hash(owner),
        "variant": str(cfg.partition),
        "mixing_weight": (None if partition.definition["lambda"] is None else float(partition.definition["lambda"])),
        "session_plan": plan,
        "sessions": sessions,
        "official_test_rows_read": 0,
    }
    atomic_json_dump(output / "runtime_manifest.json", report)
    return report
