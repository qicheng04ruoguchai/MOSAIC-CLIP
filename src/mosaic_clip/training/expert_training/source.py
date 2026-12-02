"""Canonical checkpoint reconstruction for MOSAIC-CLIP Mainline V2.

This is the active, no-grad subset of the released formal evaluator's source
loader.  It intentionally restores the same CLIP/EFB bank, owner map, stream
plan and frozen R0 statistics without importing a retired experiment runner.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Sequence

import clip
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from mosaic_clip.data.streams.online_dataset import OnlineIterDataset
from mosaic_clip.data.datasets import get_dataset_for_gcl
from mosaic_clip.experts.early_frozen_basis.model import EarlyFrozenBasisModel
from mosaic_clip.experts.owner_assignment.signals import FrozenPartitionState
from mosaic_clip.experts.paired_experts.core import ordered_exposed_classes
from mosaic_clip.models.lora import paired_lora as lora_clip
from mosaic_clip.data.streams.si_blurry import OnlineSampler


class FrozenReference:
    """Adapter-free CLIP path; EFB and expert deltas are functional overrides."""

    def __init__(self, clip_model: torch.nn.Module) -> None:
        self.clip = clip_model

    @torch.no_grad()
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.clip.encode_image(images).float(), dim=-1).detach()

    @torch.no_grad()
    def encode_text(self, tokens: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.clip.encode_text(tokens).float(), dim=-1).detach()


def seed_everything(seed: int) -> None:
    """Match the immutable trajectory loader's deterministic setup."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def build_session_class_plan(
    sampler: OnlineSampler, num_sessions: int
) -> list[list[int]]:
    """Reproduce the main runner's Si-Blurry session class manifest."""

    plan: list[list[int]] = []
    for session_id in range(int(num_sessions)):
        disjoint = (
            sampler.disjoint_classes[session_id]
            if session_id < len(sampler.disjoint_classes)
            else []
        )
        blurry = (
            sampler.blurry_classes[session_id]
            if session_id < len(sampler.blurry_classes)
            else []
        )
        plan.append(sorted({int(value) for value in list(disjoint) + list(blurry)}))
    return plan


def evaluation_class_orders(
    plan: Sequence[Sequence[int]], session: int
) -> tuple[list[int], list[int]]:
    all_order = ordered_exposed_classes(plan, len(plan) - 1)
    candidates = ordered_exposed_classes(plan, int(session) - 1)
    if len(all_order) < 2 or set(all_order) != set(range(len(all_order))):
        raise RuntimeError("evaluation model requires a complete contiguous class order")
    if not set(candidates).issubset(all_order):
        raise RuntimeError("candidate classes are not a subset of the model universe")
    return all_order, candidates


def restore_partition_state(raw: dict[str, torch.Tensor]) -> FrozenPartitionState:
    state = FrozenPartitionState(
        num_classes=int(raw["count"].numel()),
        feature_dim=int(raw["image_mean"].shape[1]),
    )
    fields = (
        "count",
        "image_mean",
        "image_m2",
        "profile_mean",
        "profile_count",
        "text",
        "text_valid",
    )
    for name in fields:
        target = getattr(state, name)
        target.copy_(raw[name].detach().cpu().to(target.dtype))
    return state


def build_session_model(
    seed: int,
    session: int,
    checkpoint_root: str | Path,
    device: torch.device,
) -> tuple[Any, ...]:
    """Restore one immutable canonical EFB session checkpoint.

    The tuple shape remains compatible with the retired loader while the
    unused closed-experiment observer and test dataset slots are ``None``.
    """

    seed_root = Path(checkpoint_root) / f"seed_{int(seed)}"
    checkpoint = seed_root / f"session_{int(session):02d}.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    cfg = OmegaConf.load(seed_root / "run/resolved_config.yaml")
    return _build_checkpoint_model(
        seed=int(seed), session=int(session), checkpoint=checkpoint, cfg=cfg, device=device
    )


def build_formal_run_model(
    run_dir: str | Path,
    device: torch.device,
    *,
    session: int = 10,
) -> tuple[Any, ...]:
    """Restore the immutable EFB bank produced by Mainline V2 itself.

    Formal runs keep checkpoints directly under ``run_dir/checkpoints`` rather
    than the retired nested checkpoint layout.  Both layouts share
    this single reconstruction implementation and checkpoint semantics.
    """

    root = Path(run_dir)
    checkpoint = root / "checkpoints" / f"session_{int(session):02d}.pt"
    config_path = root / "resolved_config.yaml"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    cfg = OmegaConf.load(config_path)
    seed = int(getattr(cfg, "seed", 0))
    return _build_checkpoint_model(
        seed=seed, session=int(session), checkpoint=checkpoint, cfg=cfg, device=device
    )


def build_artifact_session_model(
    artifact_seed_root: str | Path,
    config: Any,
    device: torch.device,
    *,
    session: int,
) -> tuple[Any, ...]:
    """Restore a public session artifact without consulting the source tree."""

    root = Path(artifact_seed_root)
    checkpoint = root / f"session_{int(session):02d}" / "expert.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    cfg = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    cfg.seed = int(root.name.removeprefix("seed_"))
    return _build_checkpoint_model(
        seed=int(cfg.seed), session=int(session), checkpoint=checkpoint, cfg=cfg, device=device
    )


def _build_checkpoint_model(
    *,
    seed: int,
    session: int,
    checkpoint: Path,
    cfg: Any,
    device: torch.device,
) -> tuple[Any, ...]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    seed_everything(int(seed))

    clip_model, preprocess = lora_clip.load(
        str(cfg.model_name),
        device=device,
        jit=False,
        r=int(cfg.lora_rank),
        lora_mode=str(cfg.lora_mode),
    )
    train, names = get_dataset_for_gcl(cfg, is_train=True, clip_transform=preprocess)
    online_train = OnlineIterDataset(train, iteration=1)
    sampler = OnlineSampler(
        online_train,
        num_tasks=int(cfg.gcl_sessions),
        m=int(cfg.gcl_blurry_ratio),
        n=int(cfg.gcl_disjoint_ratio),
        rnd_seed=int(seed),
        cur_iter=0,
        varing_NM=False,
        preserve_blurry_remainder=bool(
            getattr(cfg, "gcl_preserve_blurry_remainder", False)
        ),
    )
    plan = build_session_class_plan(sampler, int(cfg.gcl_sessions))
    all_order, candidates = evaluation_class_orders(plan, int(session))
    if list(payload["exposed_classes"]) != list(candidates):
        raise RuntimeError("checkpoint exposed-class set mismatch")

    tokens = clip.tokenize(
        [str(cfg.prompt_template).format(names[class_id]) for class_id in all_order]
    ).to(device)
    owner = {int(key): int(value) for key, value in payload["owner_map"].items()}
    model = EarlyFrozenBasisModel(
        clip_model,
        tokens,
        all_order,
        owner,
        "frozen_shared_basis",
        int(cfg.num_experts),
    ).to(device)
    if payload["trigger_state"]["triggered"]:
        model.expert_bank.expand_for_checkpoint_load()
    model.expert_bank.load_state_dict(payload["bank_state"], strict=True)
    with torch.no_grad():
        model.clip.logit_scale.copy_(
            payload["logit_scale"].to(
                device=device, dtype=model.clip.logit_scale.dtype
            )
        )
    model.class_owner.copy_(
        torch.tensor([owner[class_id] for class_id in range(model.num_classes)], device=device)
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    model.eval()

    frozen = FrozenReference(model.clip)
    canonical = restore_partition_state(payload["continual_state"])
    return (
        model,
        frozen,
        canonical,
        None,
        None,
        plan,
        candidates,
        cfg,
        payload,
        checkpoint,
    )
