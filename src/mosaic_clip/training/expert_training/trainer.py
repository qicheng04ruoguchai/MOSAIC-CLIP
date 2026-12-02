"""Canonical EFB seed training path owned by the Mainline V2 lifecycle.

This is a narrow extraction of the confirmed selected M1 trainer.  It
uses the existing dataset, sampler, model, loss, transition and owner commit
implementations; it intentionally contains no Router forward or evaluation on
the official test set.
"""

from __future__ import annotations

import json
import math
import os
import platform
import random
import socket
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import clip
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import Tensor
from torch.utils.data import DataLoader

from mosaic_clip.data.streams.online_dataset import OnlineIterDataset
from mosaic_clip.data.datasets import get_dataset_for_gcl
from mosaic_clip.experts.owner_assignment.commit_schedule import FixedCommitSchedule
from mosaic_clip.experts.early_frozen_basis.model import EarlyFrozenBasisModel
from mosaic_clip.experts.early_frozen_basis.transition import MaturityFreezeTrigger
from mosaic_clip.experts.paired_experts.core import (
    labels_to_candidate_positions,
    ordered_exposed_classes,
)
from mosaic_clip.experts.owner_assignment.signals import FrozenPartitionState
from mosaic_clip.experts.early_frozen_basis.shared_basis import optimizer_contains_parameter
from mosaic_clip.models.lora import paired_lora as lora_clip
from mosaic_clip.data.streams.si_blurry import OnlineSampler

from mosaic_clip.utils.artifacts import atomic_json_dump, atomic_torch_save, sha256_file, sha256_json
from mosaic_clip.utils.lineage import (
    assert_runtime_source_pin,
    checkpoint_producer,
    parent_descriptor,
    producer_context,
    validate_resume_producer,
)
from .source import FrozenReference, build_session_class_plan, seed_everything
from .trajectory import TrajectoryBatchState, TrajectoryObserver


def require_cuda(device: str | torch.device) -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("STOP_NO_CUDA: canonical EFB training has no CPU fallback")
    result = torch.device(device)
    if result.type != "cuda":
        raise RuntimeError("canonical EFB training requires an explicit CUDA device")
    torch.empty(1, device=result)
    return result


def _optimizer(parameters, cfg):
    name = str(cfg.optimizer).lower()
    kwargs = dict(
        lr=float(cfg.lr), weight_decay=float(cfg.weight_decay),
        betas=(float(cfg.beta1), float(cfg.beta2)), eps=float(cfg.optimizer_eps),
    )
    if name != "adamw":
        raise ValueError("canonical EFB optimizer identity requires AdamW")
    return torch.optim.AdamW(parameters, **kwargs)


def _local_optimizer(model: EarlyFrozenBasisModel, expert_id: int, cfg):
    bank = model.expert_bank
    parameters = (
        bank.optimizer_parameter_groups_for(int(expert_id))
        if bool(bank.text_lr_scale_explicit)
        else model.trainable_parameters_for(int(expert_id))
    )
    return _optimizer(parameters, cfg)


def _scheduler(optimizer, total_steps: int, cfg):
    warmup = (
        min(max(int(cfg.warmup_steps), 0), max(total_steps - 1, 0))
        if int(cfg.warmup_steps) >= 0
        else min(int(total_steps * float(cfg.warmup_ratio)), max(total_steps - 1, 0))
    )
    denominator = max(total_steps - warmup, 1)
    minimum = float(cfg.min_lr_ratio)
    schedule_name = str(getattr(cfg, "scheduler", "per_session_cosine")).lower()
    if schedule_name in {"cosine", "per_session_cosine", "cosine_per_session"}:
        cosine = True
    elif schedule_name in {"constant", "constant_lr"}:
        cosine = False
    else:
        raise ValueError(f"unsupported canonical session scheduler: {schedule_name}")

    def ratio(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if not cosine:
            return 1.0
        progress = min(max(float(step - warmup) / denominator, 0.0), 1.0)
        return minimum + (1.0 - minimum) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=ratio)


def _expert_config(cfg):
    """Resolve optional post-transition expert-only optimizer overrides.

    The warm shared trajectory remains canonical.  This hook is inert for all
    previously recorded configs and therefore preserves existing checkpoint semantics.
    """
    result = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    for source, target in (
        ("expert_lr", "lr"),
        ("expert_weight_decay", "weight_decay"),
        ("expert_warmup_ratio", "warmup_ratio"),
        ("expert_warmup_steps", "warmup_steps"),
        ("expert_min_lr_ratio", "min_lr_ratio"),
        ("expert_grad_clip_norm", "grad_clip_norm"),
        ("expert_scheduler", "scheduler"),
    ):
        value = cfg.get(source, None) if OmegaConf.is_config(cfg) else getattr(cfg, source, None)
        if value is not None:
            result[target] = value
    return result


def _owner_payload(path: str | Path, *, num_classes: int, num_experts: int) -> dict[int, int]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = raw.get("class_to_owner", raw.get("owner_map", raw))
    result = {int(key): int(value) for key, value in raw.items()}
    if set(result) != set(range(int(num_classes))) \
            or sorted(set(result.values())) != list(range(int(num_experts))):
        raise ValueError("canonical owner map class/expert index mismatch")
    return result


def _environment(device: torch.device) -> dict[str, Any]:
    properties = torch.cuda.get_device_properties(device)
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version,
        "python_executable": sys.executable,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": properties.name,
        "gpu_index": device.index if device.index is not None else torch.cuda.current_device(),
        "gpu_memory_bytes": int(properties.total_memory),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def _append_log(path: Path, event: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(event), sort_keys=True, default=str) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _state_payload(state: FrozenPartitionState) -> dict[str, Tensor]:
    return {
        name: getattr(state, name).detach().cpu().clone()
        for name in (
            "count", "image_mean", "image_m2", "profile_mean", "profile_count",
            "text", "text_valid",
        )
    }


def _cpu_tree(value: Any) -> Any:
    """Detach tensor state for portable, identity-stable checkpoints."""
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return value


def _restore_partition_state(state: FrozenPartitionState, payload: Mapping[str, Tensor]) -> None:
    expected = {
        "count", "image_mean", "image_m2", "profile_mean", "profile_count",
        "text", "text_valid",
    }
    if set(payload) != expected:
        raise ValueError("checkpoint continual-state schema mismatch")
    for name in expected:
        current = getattr(state, name)
        restored = payload[name].to(device=current.device, dtype=current.dtype)
        if restored.shape != current.shape:
            raise ValueError(f"checkpoint continual-state shape mismatch: {name}")
        current.copy_(restored)



def _producer_identity(cfg, *, seed: int, run_identity: Mapping[str, Any] | None, config_identity: str) -> dict[str, Any]:
    """Capture actual imported source and immutable scientific identities."""
    trainer_path = Path(__file__).resolve()
    package_root = trainer_path.parents[2]
    modules = {
        "expert_trainer": trainer_path,
        "expert_source": Path(__file__).with_name("source.py"),
        "efb_model": package_root / "experts/early_frozen_basis/model.py",
        "efb_bank": package_root / "experts/early_frozen_basis/shared_basis.py",
        "paired_experts": package_root / "experts/paired_experts/core.py",
        "owner_trainer": package_root / "experts/owner_assignment/trainer.py",
        "lineage_guard": package_root / "utils/lineage.py",
    }
    source = assert_runtime_source_pin(
        package_root=package_root,
        trainer_path=trainer_path,
        module_paths=modules,
    )
    identity = dict(run_identity or {})
    protocol_path = Path(str(cfg.artifacts.unified_protocol)).resolve()
    protocol_payload = json.loads(protocol_path.read_text(encoding="utf-8"))
    protocol_id = str(
        protocol_payload.get("protocol_id")
        or protocol_payload.get("format")
        or "UNSPECIFIED_PROTOCOL"
    )
    return producer_context(
        source=source,
        dataset=str(identity.get("dataset", cfg.dataset)),
        protocol_id=protocol_id,
        protocol_hash=sha256_file(protocol_path),
        stream_seed=int(seed),
        candidate_id=str(identity.get("candidate_id", identity.get("trial_id", "PUBLIC_PIPELINE"))),
        partition_config_hash=str(identity.get("partition_config_hash", sha256_json({
            "partition_variant": str(getattr(cfg, "partition_variant", "canonical")),
            "num_experts": int(cfg.num_experts),
            "owner_map_source": str(Path(cfg.owner_map_source).resolve()),
        }))),
        class_owner_map_hash=sha256_file(cfg.owner_map_source),
        expert_config_hash=str(identity.get("expert_config_hash", config_identity)),
    )

def _checkpoint(
    path: Path,
    *,
    model: EarlyFrozenBasisModel,
    state: FrozenPartitionState,
    schedule: FixedCommitSchedule,
    trigger: MaturityFreezeTrigger,
    seed: int,
    session_id: int,
    stream_cursor: int,
    arrival_cursor: int,
    optimizer_step: int,
    candidates: Sequence[int],
    all_order: Sequence[int],
    session_complete: bool,
    producer: Mapping[str, Any],
    parent_checkpoint_lineage: Sequence[Mapping[str, Any]],
    optimizers: Sequence[torch.optim.Optimizer] | None = None,
    schedulers: Sequence[torch.optim.lr_scheduler.LRScheduler] | None = None,
) -> dict[str, Any]:
    payload = {
        "format": "mosaic_clip_release_efb_checkpoint_v1",
        "seed": int(seed),
        "variant": "M1",
        "bank_state": {key: value.detach().cpu() for key, value in model.expert_bank.state_dict().items()},
        "logit_scale": model.clip.logit_scale.detach().cpu(),
        "continual_state": _state_payload(state),
        # ``owner_map`` remains the immutable external 100-class map for
        # checkpoint loader compatibility.  Causal commit state is separate.
        "owner_map": dict(schedule.final_owner),
        "final_owner_map": dict(schedule.final_owner),
        "schedule_state": {
            "committed_owner": dict(schedule.owner),
            "classes": {key: list(value) for key, value in schedule.classes.items()},
            "sample_load": list(schedule.sample_load),
        },
        "trigger_state": trigger.state_dict(),
        "transition_metadata": dict(model.transition_metadata),
        "session_index": int(session_id),
        "stream_cursor": int(stream_cursor),
        "arrival_cursor": int(arrival_cursor),
        "optimizer_step": int(optimizer_step),
        "session_complete": bool(session_complete),
        "optimizer_state": (
            [_cpu_tree(value.state_dict()) for value in optimizers]
            if optimizers is not None else []
        ),
        "scheduler_state": (
            [_cpu_tree(value.state_dict()) for value in schedulers]
            if schedulers is not None else []
        ),
        "optimizer_semantics": (
            "session_local_expert_optimizers" if model.expert_bank.transitioned
            else "session_warm_shared_optimizer"
        ),
        "expert_adaptation_optimizer": model.expert_bank.adaptation_metadata(),
        "exposed_classes": list(map(int, candidates)),
        "class_index": list(map(int, all_order)),
        "expert_index": list(range(model.num_experts)),
        "rng_state": {
            "python": random.getstate(), "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(), "torch_cuda_all": torch.cuda.get_rng_state_all(),
        },
        "producer_identity": checkpoint_producer(
            producer,
            completed_session=(
                int(session_id) + 1 if session_complete else max(int(session_id), 0)
            ),
        ),
        "parent_checkpoint_lineage": [dict(value) for value in parent_checkpoint_lineage],
    }
    atomic_torch_save(path, payload)
    return {
        "path": str(path.resolve()), "sha256": sha256_file(path),
        "session": int(session_id), "session_complete": bool(session_complete),
        "stream_cursor": int(stream_cursor), "arrival_cursor": int(arrival_cursor),
        "optimizer_step": int(optimizer_step),
        "producer_identity_sha256": sha256_json(payload["producer_identity"]),
    }


def _restore_session_boundary(
    checkpoint_path: Path,
    *,
    output: Path,
    model: EarlyFrozenBasisModel,
    state: FrozenPartitionState,
    schedule: FixedCommitSchedule,
    trigger: MaturityFreezeTrigger,
    seed: int,
    all_order: Sequence[int],
    producer: Mapping[str, Any],
) -> dict[str, Any]:
    checkpoint_path = checkpoint_path.resolve()
    checkpoint_root = (output / "checkpoints").resolve()
    if checkpoint_root not in checkpoint_path.parents:
        raise ValueError("resume checkpoint must belong to the selected run directory")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("format") != "mosaic_clip_release_efb_checkpoint_v1":
        raise ValueError("unsupported EFB resume checkpoint")
    # Fail closed before any model, optimizer, scheduler, or RNG restoration.
    validate_resume_producer(payload, producer)
    if int(payload.get("seed", -1)) != int(seed) or payload.get("variant") != "M1":
        raise ValueError("resume seed/variant identity mismatch")
    if not bool(payload.get("session_complete", False)):
        raise ValueError("EFB resume is permitted only at a complete session boundary")
    if list(payload.get("class_index", [])) != list(map(int, all_order)):
        raise ValueError("resume class-index identity mismatch")
    if list(payload.get("expert_index", [])) != list(range(model.num_experts)):
        raise ValueError("resume expert-index identity mismatch")
    if payload["trigger_state"]["triggered"]:
        model.expert_bank.expand_for_checkpoint_load()
    model.expert_bank.load_state_dict(payload["bank_state"], strict=True)
    with torch.no_grad():
        model.clip.logit_scale.copy_(payload["logit_scale"].to(model.clip.logit_scale))
    _restore_partition_state(state, payload["continual_state"])
    schedule_state = payload["schedule_state"]
    schedule.owner = {int(key): int(value) for key, value in schedule_state["committed_owner"].items()}
    schedule.classes = {
        int(key): [int(value) for value in values]
        for key, values in schedule_state["classes"].items()
    }
    schedule.sample_load = [int(value) for value in schedule_state["sample_load"]]
    if any(schedule.final_owner.get(key) != value for key, value in schedule.owner.items()):
        raise ValueError("resume committed owner map differs from immutable owner map")
    model.class_owner.fill_(-1)
    for class_id, owner in schedule.owner.items():
        model.class_owner[int(class_id)] = int(owner)
    trigger.load_state_dict(payload["trigger_state"])
    model.transition_metadata = dict(payload.get("transition_metadata", {}))
    random.setstate(payload["rng_state"]["python"])
    np.random.set_state(payload["rng_state"]["numpy"])
    torch.set_rng_state(payload["rng_state"]["torch_cpu"])
    torch.cuda.set_rng_state_all(payload["rng_state"]["torch_cuda_all"])
    return payload


@torch.no_grad()
def _prepare_post_transition(
    model, images, labels, candidates, routing_owner, active_owner, frozen_image, frozen_text,
    candidate_owner_override=None,
):
    tokens = model.candidate_tokens(candidates)
    local = labels_to_candidate_positions(labels, candidates)
    candidate_ids = torch.tensor(candidates, device=labels.device)
    candidate_owner = (
        model.class_owner.index_select(0, candidate_ids)
        if candidate_owner_override is None
        else candidate_owner_override.to(device=labels.device, dtype=torch.long)
    )
    if candidate_owner.shape != candidate_ids.shape:
        raise ValueError("candidate-owner override shape differs from exposed classes")
    routed_image, routed_text = frozen_image.clone(), frozen_text.clone()
    for expert in sorted(int(value) for value in routing_owner.unique().tolist() if int(value) >= 0):
        rows = torch.nonzero(routing_owner == expert, as_tuple=False).flatten()
        if rows.numel():
            routed_image.index_copy_(
                0, rows, F.normalize(model._encode_image(images.index_select(0, rows), expert), dim=-1)
            )
        text = F.normalize(model._encode_text(tokens, expert), dim=-1)
        text_rows = torch.nonzero(candidate_owner == expert, as_tuple=False).flatten()
        if text_rows.numel():
            routed_text.index_copy_(0, text_rows, text.index_select(0, text_rows))
    present = sorted(int(value) for value in active_owner.unique().tolist() if int(value) >= 0)
    return {
        "images": images, "tokens": tokens, "local_labels": local,
        "candidate_owner": candidate_owner, "present": present,
        "image_indices": {
            expert: torch.nonzero(active_owner == expert, as_tuple=False).flatten()
            for expert in present
        },
        "routed_image_detached": routed_image.detach(),
        "routed_text_detached": routed_text.detach(),
    }


@torch.no_grad()
def _transition_with_parity(model, images, labels, candidates, trigger) -> dict[str, Any]:
    tokens = model.candidate_tokens(candidates)
    local = labels_to_candidate_positions(labels, candidates)
    before_image = F.normalize(model._encode_image(images, None), dim=-1)
    before_text = F.normalize(model._encode_text(tokens, None), dim=-1)
    before = model.clip.logit_scale.exp() * before_image @ before_text.t()
    metadata = model.transition(
        sample_index=int(trigger.freeze_sample_index),
        exposed_classes=trigger.freeze_exposed_classes,
        mature_classes=trigger.freeze_mature_class_ids,
    )
    after_image = F.normalize(model._encode_image(images, 0), dim=-1)
    after_text = F.normalize(model._encode_text(tokens, 0), dim=-1)
    after = model.clip.logit_scale.exp() * after_image @ after_text.t()
    max_abs = float((after - before).abs().max())
    disagreement = int(after.argmax(-1).ne(before.argmax(-1)).sum())
    torch.testing.assert_close(after, before, atol=3.337860107421875e-5, rtol=1e-6)
    if disagreement:
        raise AssertionError("EFB transition changed top-1 prediction")
    return {**metadata, "scaled_logit_max_abs": max_abs, "top1_disagreement_count": 0, "passed": True}


def setup_training(cfg, seed: int, device: torch.device):
    seed_everything(seed)
    clip_model, preprocess = lora_clip.load(
        str(cfg.model_name), device=device, jit=False,
        r=int(cfg.lora_rank), lora_mode=str(cfg.lora_mode),
    )
    if not next(clip_model.parameters()).is_cuda:
        raise AssertionError("canonical EFB CLIP source is not CUDA")
    train, names = get_dataset_for_gcl(cfg, is_train=True, clip_transform=preprocess)
    online_train = OnlineIterDataset(train, iteration=1)
    sampler = OnlineSampler(
        online_train, num_tasks=int(cfg.gcl_sessions), m=int(cfg.gcl_blurry_ratio),
        n=int(cfg.gcl_disjoint_ratio), rnd_seed=int(seed), cur_iter=0, varing_NM=False,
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
    tokens = clip.tokenize([
        str(cfg.prompt_template).format(names[class_id]) for class_id in all_order
    ]).to(device)
    owner = _owner_payload(
        cfg.owner_map_source, num_classes=num_classes, num_experts=num_experts
    )
    schedule = FixedCommitSchedule.load(cfg.owner_map_source, cfg.commit_records_source)
    model = EarlyFrozenBasisModel(
        clip_model, tokens, all_order, owner, "frozen_shared_basis", int(cfg.num_experts)
    ).to(device)
    model.class_owner.fill_(-1)
    frozen = FrozenReference(model.clip)
    state = FrozenPartitionState(num_classes=num_classes)
    trigger = MaturityFreezeTrigger(int(cfg.maturity_samples), int(cfg.freeze_mature_classes))
    return model, frozen, state, schedule, trigger, online_train, sampler, plan, all_order, preprocess


def run_efb_train_record(
    cfg,
    *,
    seed: int,
    device: str | torch.device,
    output: str | Path,
    observer_enabled: bool = True,
    max_sessions: int = 0,
    max_train_batches: int = 0,
    finalize_observer: bool = True,
    resume_from: str | Path | None = None,
    run_identity: Mapping[str, Any] | None = None,
    causal_sidecar: Any | None = None,
    assignment_controller: Any | None = None,
) -> dict[str, Any]:
    """Run or session-boundary-resume the canonical path.

    Smoke limits are explicit and their checkpoints are deliberately marked
    non-resumable.  A formal resume is accepted only when config, checkpoint,
    stream cursor and trajectory ledger all agree.
    """

    # Match the released deterministic execution contract.  These settings are
    # part of source identity and make observer on/off comparisons meaningful.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(int(os.environ.get("MOSAIC_CLIP_CPU_THREADS", "1")))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = require_cuda(device)
    output = Path(output)
    resuming = resume_from is not None
    if resuming:
        if not output.is_dir():
            raise FileNotFoundError("selected EFB resume run directory does not exist")
    else:
        output.mkdir(parents=True, exist_ok=False)
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    cfg.device = str(device)
    cfg.seed = int(seed)
    resolved = OmegaConf.to_container(cfg, resolve=True)
    config_identity = sha256_json(resolved)
    producer = _producer_identity(
        cfg, seed=int(seed), run_identity=run_identity, config_identity=config_identity
    )
    preflight_resume_payload = None
    if resuming:
        preflight_resume_payload = torch.load(
            Path(resume_from), map_location="cpu", weights_only=False
        )
        # The formal mismatch path ends here, before model construction or optimizer steps.
        validate_resume_producer(preflight_resume_payload, producer)
    if resuming:
        previous_cfg = OmegaConf.load(output / "resolved_config.yaml")
        if sha256_json(OmegaConf.to_container(previous_cfg, resolve=True)) != config_identity:
            raise ValueError("resume resolved-config identity mismatch")
    else:
        OmegaConf.save(cfg, output / "resolved_config.yaml")
    if run_identity is not None:
        identity_payload = dict(run_identity)
        identity_payload["training_config_identity"] = config_identity
        if resuming:
            existing_identity = json.loads((output / "run_identity.json").read_text())
            if existing_identity != identity_payload:
                raise ValueError("resume run identity mismatch")
        else:
            atomic_json_dump(output / "run_identity.json", identity_payload)
    environment = _environment(device)
    environment["deterministic_execution"] = {
        "algorithms": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "torch_num_threads": torch.get_num_threads(),
    }
    if not resuming:
        atomic_json_dump(output / "environment.json", environment)
    log_path = output / "train.jsonl"
    _append_log(
        log_path,
        {"event": "run_resume" if resuming else "run_start", "seed": seed,
         "environment": environment, "resume_from": str(resume_from) if resuming else None},
    )
    started = time.time()
    (
        model, frozen, state, schedule, trigger, online_train, sampler, plan,
        all_order, preprocess,
    ) = setup_training(cfg, seed, device)
    expert_cfg = _expert_config(cfg)
    text_lr_scale_explicit = "text_lr_scale" in cfg
    model.expert_bank.configure_local_adaptation(
        vision_learning_rate=float(expert_cfg.lr),
        text_lr_scale=float(cfg.get("text_lr_scale", 1.0)),
        explicit=text_lr_scale_explicit,
    )
    if causal_sidecar is not None:
        causal_sidecar.bind(
            model=model, frozen=frozen, state=state, schedule=schedule,
            dataset=online_train, plan=plan, all_order=all_order, cfg=cfg,
            seed=seed, device=device,
        )
    if assignment_controller is not None:
        assignment_controller.bind(
            model=model, schedule=schedule, plan=plan, all_order=all_order,
            cfg=cfg, seed=seed, device=device, output=output,
        )
    stream_identity = sha256_json(plan)
    transform_definition = {
        "kind": "deterministic_clip_resize_center_crop_rgb_tensor_normalize",
        "repr": repr(preprocess),
        "dataset": f"{cfg.dataset}-train",
        "dataset_root": str(cfg.dataset_root),
    }
    observer = None
    if observer_enabled:
        observer = TrajectoryObserver(
            output / "trajectory",
            identity={
                "stream_identity": stream_identity,
                "transform_replay_identity": sha256_json(transform_definition),
                "efb_config_identity": config_identity,
            },
            class_index=all_order, expert_index=range(int(cfg.num_experts)),
            transform_replay_identity=transform_definition,
        )
        if not resuming:
            observer.record_event("warmup_start", stream_position=0, optimizer_step=0)
    checkpoint_index_path = output / "checkpoint_index.json"
    checkpoint_lineage: list[dict[str, Any]] = []
    if resuming:
        checkpoints = json.loads(checkpoint_index_path.read_text(encoding="utf-8"))["checkpoints"]
        resume_payload = _restore_session_boundary(
            Path(resume_from), output=output, model=model, state=state,
            schedule=schedule, trigger=trigger, seed=seed, all_order=all_order,
            producer=producer,
        )
        checkpoint_lineage = [
            dict(value) for value in resume_payload.get("parent_checkpoint_lineage", [])
        ]
        checkpoint_lineage.append(parent_descriptor(
            path=Path(resume_from),
            file_sha256=sha256_file(resume_from),
            payload=resume_payload,
        ))
        if causal_sidecar is not None:
            causal_sidecar.resume(
                checkpoint_path=Path(resume_from), payload=resume_payload,
            )
        if assignment_controller is not None and hasattr(assignment_controller, "resume"):
            assignment_controller.resume(
                checkpoint_path=Path(resume_from), payload=resume_payload,
            )
        global_position = int(resume_payload["stream_cursor"])
        arrival_position = int(resume_payload["arrival_cursor"])
        optimizer_step = int(resume_payload["optimizer_step"])
        start_session = int(resume_payload["session_index"]) + 1
        if observer_enabled:
            if observer is None or observer.store.complete:
                raise ValueError("resume trajectory ledger must exist and remain in progress")
            if int(observer.store.manifest["rows"]) != arrival_position:
                raise ValueError("resume trajectory row count differs from checkpoint arrival cursor")
            if not observer.events or observer.events[-1].get("event") != "session_boundary":
                raise ValueError("resume trajectory does not end at a session boundary")
            if int(observer.events[-1].get("session", -1)) != start_session:
                raise ValueError("resume trajectory session differs from checkpoint")
        else:
            identity = json.loads((output / "run_identity.json").read_text(encoding="utf-8"))
            if bool(identity.get("observer_enabled", False)):
                raise ValueError("observer-enabled source run cannot resume with observer disabled")
        phase_rows = json.loads((output / "phase_metrics.json").read_text(encoding="utf-8"))
        if len(phase_rows) != start_session:
            raise ValueError("resume phase metrics differ from checkpoint session")
        update_counts = [int(value) for value in phase_rows[-1]["expert_update_counts"]]
    else:
        checkpoints: list[dict[str, Any]] = []
        checkpoints.append(_checkpoint(
            output / "checkpoints/session_00_init.pt", model=model, state=state,
            schedule=schedule, trigger=trigger, seed=seed, session_id=-1,
            stream_cursor=0, arrival_cursor=0, optimizer_step=0, candidates=[],
            all_order=all_order, session_complete=False,
            producer=producer, parent_checkpoint_lineage=checkpoint_lineage,
        ))
        checkpoint_lineage.append(parent_descriptor(
            path=checkpoints[-1]["path"], file_sha256=checkpoints[-1]["sha256"],
            payload=torch.load(checkpoints[-1]["path"], map_location="cpu", weights_only=False),
        ))
        atomic_json_dump(checkpoint_index_path, {"checkpoints": checkpoints})
        global_position = arrival_position = optimizer_step = start_session = 0
        update_counts = [0] * int(cfg.num_experts)
        phase_rows: list[dict[str, Any]] = []
    replay_verification: dict[str, Any] | None = None
    persistent_local_optimizers = None
    pending_persistent_optimizer_state = (
        resume_payload.get("optimizer_state")
        if resuming and bool(resume_payload["trigger_state"]["triggered"])
        else None
    )
    transition_audit = (
        json.loads((output / "transition_parity.json").read_text(encoding="utf-8"))
        if resuming and (output / "transition_parity.json").is_file() else None
    )
    sessions = min(int(cfg.gcl_sessions), int(max_sessions)) if max_sessions else int(cfg.gcl_sessions)
    if start_session >= sessions:
        raise ValueError("resume checkpoint is already at or beyond the requested final session")
    for session_id in range(start_session, sessions):
        sampler.set_task(session_id)
        candidates = ordered_exposed_classes(plan, session_id)
        loader = DataLoader(
            online_train, batch_size=int(cfg.train_batch_size), sampler=sampler,
            num_workers=int(cfg.num_workers), pin_memory=True,
        )
        model.train()
        total_steps = max(int(cfg.session_epochs) * len(loader), 1)
        if causal_sidecar is not None:
            causal_sidecar.session_start(
                session_id=session_id, candidates=candidates,
                total_steps=total_steps,
            )
        if model.expert_bank.transitioned:
            if assignment_controller is not None and bool(
                getattr(assignment_controller, "persistent_optimizers", False)
            ):
                if persistent_local_optimizers is None:
                    persistent_local_optimizers = [
                        _local_optimizer(model, k, expert_cfg)
                        for k in range(model.num_experts)
                    ]
                local_optimizers = persistent_local_optimizers
                if pending_persistent_optimizer_state is not None:
                    if len(pending_persistent_optimizer_state) != model.num_experts:
                        raise ValueError("persistent optimizer checkpoint cardinality mismatch")
                    for optimizer, state_dict in zip(
                        local_optimizers, pending_persistent_optimizer_state
                    ):
                        optimizer.load_state_dict(state_dict)
                    pending_persistent_optimizer_state = None
            else:
                local_optimizers = [
                    _local_optimizer(model, k, expert_cfg)
                    for k in range(model.num_experts)
                ]
            local_schedulers = [_scheduler(value, total_steps, expert_cfg) for value in local_optimizers]
            warm_optimizer = warm_scheduler = None
        else:
            warm_optimizer = _optimizer(model.trainable_parameters_for(), cfg)
            warm_scheduler = _scheduler(warm_optimizer, total_steps, cfg)
            local_optimizers = local_schedulers = None
        candidate_set = set(candidates)
        tokens = model.candidate_tokens(candidates)
        with torch.no_grad():
            frozen_text = frozen.encode_text(tokens)
            state.expose_text(candidates, frozen_text)
        session_loss = 0.0
        session_anchors = session_batches = 0
        for _epoch in range(int(cfg.session_epochs)):
            for batch_id, (images_cpu, labels_cpu, sample_ids_cpu) in enumerate(loader):
                raw_images = images_cpu.to(device, non_blocking=True)
                raw_labels = labels_cpu.to(device, non_blocking=True).long()
                raw_sample_ids = torch.as_tensor(sample_ids_cpu).long()
                raw_count = int(raw_labels.numel())
                session_batches += 1
                valid = torch.tensor(
                    [int(value) in candidate_set for value in raw_labels.detach().cpu().tolist()],
                    dtype=torch.bool, device=device,
                )
                was_transitioned = bool(model.expert_bank.transitioned)
                if causal_sidecar is not None:
                    deferred_sidecar_update = causal_sidecar.pre_update_batch(
                        images=raw_images, labels=raw_labels,
                        sample_ids=raw_sample_ids, session_id=session_id,
                        batch_id=batch_id, candidates=candidates,
                        transitioned=was_transitioned,
                    )
                    if deferred_sidecar_update:
                        # The CPU dataloader batch remains the exact source of
                        # ``raw_images``.  Release its duplicate source-device
                        # allocation while the independent sidecar performs a
                        # canonical full-graph update, then restore it before
                        # any EFB/partition operation consumes the batch.
                        del raw_images
                        park_bank = bool(getattr(
                            causal_sidecar, "park_source_bank_during_update", False
                        ))
                        bank_parameter_ids = (
                            tuple(id(value) for value in model.expert_bank.parameters())
                            if park_bank else ()
                        )
                        if park_bank:
                            model.expert_bank.to("cpu")
                        try:
                            causal_sidecar.run_deferred_anchor_update()
                        finally:
                            if park_bank:
                                model.expert_bank.to(device)
                                if tuple(id(value) for value in model.expert_bank.parameters()) != bank_parameter_ids:
                                    raise AssertionError(
                                        "sidecar resource parking changed EFB parameter identity"
                                    )
                            raw_images = images_cpu.to(device, non_blocking=True)
                trigger_row = None
                owner_before_all = torch.empty(raw_count, dtype=torch.long, device=device)
                active_before_all = torch.zeros(
                    raw_count, model.num_experts, dtype=torch.bool, device=device
                )
                for raw_row, class_value in enumerate(raw_labels.tolist()):
                    owner_before_all[raw_row] = schedule.owner.get(int(class_value), -1)
                    if schedule.owner:
                        active_before_all[raw_row, list(sorted(set(schedule.owner.values())))] = True
                if bool(valid.any()):
                    images, labels = raw_images[valid], raw_labels[valid]
                    routing_owner = torch.full_like(labels, -1)
                    global_start = global_position
                    with torch.no_grad():
                        frozen_image = frozen.encode_image(images)
                        probabilities = (
                            model.clip.logit_scale.detach().exp() * frozen_image @ frozen_text.t()
                        ).softmax(-1)
                        row = 0
                        for raw_row, raw_class_value in enumerate(raw_labels.tolist()):
                            owner_before_all[raw_row] = schedule.owner.get(int(raw_class_value), -1)
                            active_before_all[raw_row].zero_()
                            if schedule.owner:
                                active_before_all[raw_row, list(sorted(set(schedule.owner.values())))] = True
                            if not bool(valid[raw_row]):
                                continue
                            class_value = int(labels[row])
                            count = state.update_one(class_value, frozen_image[row], probabilities[row], candidates)
                            committed_before = class_value in schedule.owner
                            owner = schedule.after_sample(class_value, global_position, count)
                            if observer is not None and owner >= 0 and not committed_before:
                                observer.record_event(
                                    "owner_commit", class_id=int(class_value), expert_id=int(owner),
                                    stream_position=arrival_position + raw_row,
                                    canonical_stream_position=global_position,
                                    class_count=int(count),
                                )
                            if owner >= 0:
                                routing_owner[row] = owner
                            global_position += 1
                            if (
                                not was_transitioned and trigger_row is None
                                and trigger.check_after_observation(
                                    state.count, global_position, candidates
                                )
                            ):
                                trigger_row = row
                            row += 1
                        for class_id, owner in schedule.owner.items():
                            model.class_owner[class_id] = owner
                else:
                    global_start = global_position

                if observer is not None:
                    observer.record_batch(
                        images=raw_images, sample_ids=raw_sample_ids, labels=raw_labels,
                        state=TrajectoryBatchState(
                            session_id, batch_id, arrival_position, optimizer_step,
                            f"owner-events@{arrival_position}:{arrival_position + raw_count}",
                            f"partition-state@{global_start}:{global_position}",
                            "pre_optimizer_post_partition_observation",
                        ),
                        exposed_class_mask=torch.tensor(
                            [class_id in candidate_set for class_id in all_order],
                            dtype=torch.bool, device=device,
                        ),
                        active_expert_mask=active_before_all,
                        current_owner=owner_before_all,
                    )
                    if replay_verification is None:
                        python_rng = random.getstate()
                        numpy_rng = np.random.get_state()
                        torch_rng = torch.get_rng_state().clone()
                        cuda_rng = [value.clone() for value in torch.cuda.get_rng_state_all()]
                        replay_verification = observer.verify_replay(
                            lambda sample_id: online_train[int(sample_id)][0],
                            limit=min(4, len(raw_sample_ids)),
                        )
                        if random.getstate() != python_rng:
                            raise AssertionError("trajectory replay changed Python RNG")
                        current_numpy = np.random.get_state()
                        if current_numpy[0] != numpy_rng[0] or not np.array_equal(current_numpy[1], numpy_rng[1]) or current_numpy[2:] != numpy_rng[2:]:
                            raise AssertionError("trajectory replay changed NumPy RNG")
                        if not torch.equal(torch.get_rng_state(), torch_rng):
                            raise AssertionError("trajectory replay changed Torch CPU RNG")
                        if any(not torch.equal(a, b) for a, b in zip(torch.cuda.get_rng_state_all(), cuda_rng)):
                            raise AssertionError("trajectory replay changed CUDA RNG")
                arrival_position += raw_count
                if not bool(valid.any()):
                    if max_train_batches and session_batches >= int(max_train_batches):
                        break
                    continue
                if not was_transitioned:
                    warm_count = len(labels) if trigger_row is None else trigger_row + 1
                    warm_mask = torch.arange(len(labels), device=device) < warm_count
                    warm_optimizer.zero_grad(set_to_none=True)
                    loss, _logits, _image, _text, anchors = model.warm_clip_pair_loss(
                        images, labels, candidates, warm_mask
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.trainable_parameters_for(), float(cfg.grad_clip_norm)
                    )
                    warm_optimizer.step()
                    warm_scheduler.step()
                    optimizer_step += 1
                    session_loss += float(loss.detach()) * int(anchors.numel())
                    session_anchors += int(anchors.numel())
                    if trigger_row is not None:
                        transition_audit = _transition_with_parity(
                            model, images, labels, candidates, trigger
                        )
                        atomic_json_dump(output / "transition_parity.json", transition_audit)
                        if observer is not None:
                            observer.record_event(
                                "warmup_end", stream_position=int(trigger.freeze_sample_index),
                                optimizer_step=optimizer_step,
                            )
                            observer.record_event(
                                "svd_transition_shared_basis_freeze",
                                **model.transition_metadata,
                            )
                        if causal_sidecar is not None:
                            causal_sidecar.transition(
                                session_id=session_id,
                                arrival_cursor=arrival_position,
                                optimizer_step=optimizer_step,
                                transition_metadata=model.transition_metadata,
                            )
                        warm_optimizer = warm_scheduler = None
                        local_optimizers = [
                            _local_optimizer(model, k, expert_cfg)
                            for k in range(model.num_experts)
                        ]
                        if assignment_controller is not None and bool(
                            getattr(assignment_controller, "persistent_optimizers", False)
                        ):
                            persistent_local_optimizers = local_optimizers
                        local_schedulers = [_scheduler(value, total_steps, expert_cfg) for value in local_optimizers]
                        checkpoints.append(_checkpoint(
                            output / "checkpoints/basis_freeze.pt", model=model, state=state,
                            schedule=schedule, trigger=trigger, seed=seed, session_id=session_id,
                            stream_cursor=global_position, arrival_cursor=arrival_position,
                            optimizer_step=optimizer_step, candidates=candidates,
                            all_order=all_order, session_complete=False,
                            producer=producer, parent_checkpoint_lineage=checkpoint_lineage,
                            optimizers=local_optimizers, schedulers=local_schedulers,
                        ))
                        checkpoint_lineage.append(parent_descriptor(
                            path=checkpoints[-1]["path"], file_sha256=checkpoints[-1]["sha256"],
                            payload=torch.load(checkpoints[-1]["path"], map_location="cpu", weights_only=False),
                        ))
                        atomic_json_dump(checkpoint_index_path, {"checkpoints": checkpoints})
                if model.expert_bank.transitioned:
                    active_owner = routing_owner.clone()
                    if trigger_row is not None:
                        active_owner[: trigger_row + 1] = -1
                    candidate_owner_override = None
                    if assignment_controller is not None:
                        routing_owner, active_owner, candidate_owner_override = (
                            assignment_controller.resolve(
                                labels=labels, session_id=session_id, candidates=candidates,
                                routing_owner=routing_owner, active_owner=active_owner,
                                trigger_row=trigger_row,
                            )
                        )
                    prepared = _prepare_post_transition(
                        model, images, labels, candidates, routing_owner, active_owner,
                        frozen_image, frozen_text, candidate_owner_override,
                    )
                    effective_count = sum(
                        int(prepared["image_indices"][expert].numel())
                        for expert in prepared["present"]
                    )
                    shared_hash = model.expert_bank.shared_basis_hash()
                    for expert in prepared["present"]:
                        inactive = {
                            other: tuple(value.detach().clone() for value in model.trainable_parameters_for(other))
                            for other in range(model.num_experts) if other != expert
                        }
                        optimizer = local_optimizers[expert]
                        if any(
                            value.requires_grad or optimizer_contains_parameter(optimizer, value)
                            for value in model.expert_bank.shared_a.parameters()
                        ):
                            raise AssertionError("frozen shared A entered local optimizer")
                        optimizer.zero_grad(set_to_none=True)
                        loss, anchors = model.prepared_owner_group_clip_pair_loss(prepared, expert)
                        raw_loss = loss
                        if assignment_controller is not None:
                            loss = loss * float(assignment_controller.loss_scale(
                                expert_id=expert, active_count=int(anchors.numel()),
                                effective_count=effective_count,
                            ))
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            model.trainable_parameters_for(expert), float(expert_cfg.grad_clip_norm)
                        )
                        optimizer.step()
                        local_schedulers[expert].step()
                        for other, before in inactive.items():
                            if any(
                                not torch.equal(old, new.detach())
                                for old, new in zip(before, model.trainable_parameters_for(other))
                            ):
                                raise AssertionError("inactive expert changed")
                        model.expert_bank.assert_shared_basis_frozen(shared_hash)
                        count = int(anchors.numel())
                        schedule.add_sample_load(expert, count)
                        update_counts[expert] += 1
                        optimizer_step += 1
                        session_loss += float(raw_loss.detach()) * count
                        session_anchors += count
                        if assignment_controller is not None:
                            assignment_controller.record_optimizer_step(expert, count)
                    if assignment_controller is not None:
                        assignment_controller.record_effective_batch(
                            labels=labels, sample_ids=raw_sample_ids[valid.detach().cpu()],
                            active_owner=active_owner, session_id=session_id,
                            batch_id=batch_id, effective_count=effective_count,
                        )
                # Optional formal observers may defer their disjoint
                # post-label update until the canonical owner commit and
                # owner-expert update above have completed.  Prior
                # sidecars do not implement this hook, so their numerical
                # semantics and all V2 artifact identities remain unchanged.
                if causal_sidecar is not None and hasattr(causal_sidecar, "post_label_update"):
                    park_bank = bool(getattr(
                        causal_sidecar, "park_source_bank_during_update", False
                    ))
                    bank_parameter_ids = (
                        tuple(id(value) for value in model.expert_bank.parameters())
                        if park_bank else ()
                    )
                    if park_bank:
                        model.expert_bank.to("cpu")
                    try:
                        causal_sidecar.post_label_update()
                    finally:
                        if park_bank:
                            model.expert_bank.to(device)
                            if tuple(id(value) for value in model.expert_bank.parameters()) != bank_parameter_ids:
                                raise AssertionError(
                                    "post-label sidecar parking changed EFB parameter identity"
                                )
                progress = {
                    "format": "mosaic_clip_release_efb_progress_v1",
                    "status": "running", "pid": os.getpid(), "session": session_id + 1,
                    "batch": session_batches, "arrival_cursor": arrival_position,
                    "canonical_stream_cursor": global_position,
                    "optimizer_step": optimizer_step,
                    "transitioned": bool(model.expert_bank.transitioned),
                    "mean_loss_so_far": session_loss / max(session_anchors, 1),
                    "observer_rows": int(observer.store.manifest["rows"]) if observer else 0,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                atomic_json_dump(output / "progress.json", progress)
                _append_log(log_path, {"event": "batch_end", **progress})
                if max_train_batches and session_batches >= int(max_train_batches):
                    break
            if max_train_batches and session_batches >= int(max_train_batches):
                break
        if not max_train_batches:
            forced_commits = schedule.commit_forced_at_session_boundary(
                session_id, global_position, state.count
            )
            for class_id in forced_commits:
                owner = schedule.owner[class_id]
                model.class_owner[class_id] = owner
                if observer is not None:
                    observer.record_event(
                        "owner_commit", class_id=int(class_id), expert_id=int(owner),
                        stream_position=arrival_position,
                        canonical_stream_position=global_position,
                        class_count=int(state.count[class_id]),
                        forced_commit=True,
                    )
            schedule.validate_session(session_id, global_position)
        phase_rows.append({
            "session": session_id + 1, "batches": session_batches,
            "stream_cursor": global_position, "arrival_cursor": arrival_position,
            "optimizer_step": optimizer_step,
            "mean_loss": session_loss / max(session_anchors, 1),
            "transitioned": bool(model.expert_bank.transitioned),
            "learning_rate": float(cfg.lr),
            "post_transition_expert_learning_rate": float(expert_cfg.lr),
            "vision_expert_learning_rate": float(expert_cfg.lr),
            "text_expert_learning_rate": (
                float(expert_cfg.lr) * float(cfg.get("text_lr_scale", 1.0))
            ),
            "text_lr_scale": float(cfg.get("text_lr_scale", 1.0)),
            "expert_adaptation_optimizer": model.expert_bank.adaptation_metadata(),
            "expert_update_counts": list(update_counts),
        })
        atomic_json_dump(output / "phase_metrics.json", phase_rows)
        checkpoints.append(_checkpoint(
            output / f"checkpoints/session_{session_id + 1:02d}.pt", model=model,
            state=state, schedule=schedule, trigger=trigger, seed=seed,
            session_id=session_id, stream_cursor=global_position,
            arrival_cursor=arrival_position, optimizer_step=optimizer_step,
            candidates=candidates, all_order=all_order,
            session_complete=not bool(max_train_batches),
            producer=producer, parent_checkpoint_lineage=checkpoint_lineage,
            optimizers=(local_optimizers if model.expert_bank.transitioned else [warm_optimizer]),
            schedulers=(local_schedulers if model.expert_bank.transitioned else [warm_scheduler]),
        ))
        checkpoint_lineage.append(parent_descriptor(
            path=checkpoints[-1]["path"], file_sha256=checkpoints[-1]["sha256"],
            payload=torch.load(checkpoints[-1]["path"], map_location="cpu", weights_only=False),
        ))
        atomic_json_dump(checkpoint_index_path, {"checkpoints": checkpoints})
        if causal_sidecar is not None:
            causal_sidecar.session_end(
                session_id=session_id, checkpoint=checkpoints[-1],
                arrival_cursor=arrival_position, optimizer_step=optimizer_step,
            )
        if assignment_controller is not None:
            assignment_controller.session_end(
                session_id=session_id, checkpoint=checkpoints[-1],
                arrival_cursor=arrival_position, optimizer_step=optimizer_step,
            )
        if observer is not None:
            observer.record_event(
                "session_boundary", session=session_id + 1,
                stream_position=arrival_position, canonical_stream_position=global_position,
                optimizer_step=optimizer_step,
                checkpoint=checkpoints[-1],
            )
        _append_log(log_path, {"event": "session_end", **phase_rows[-1], "checkpoint": checkpoints[-1]})
    if sessions == int(cfg.gcl_sessions) and not max_train_batches:
        schedule.validate_final()
    if observer is not None and finalize_observer:
        observer.finalize()
    sidecar_report = causal_sidecar.finalize() if causal_sidecar is not None else None
    assignment_report = (
        assignment_controller.finalize() if assignment_controller is not None else None
    )
    manifest = {
        "format": "mosaic_clip_release_efb_run_v1",
        "status": "complete" if sessions == int(cfg.gcl_sessions) and not max_train_batches else "smoke_complete",
        "seed": int(seed), "config_identity": config_identity,
        "stream_identity": stream_identity,
        "owner_map_identity": sha256_file(cfg.owner_map_source),
        "commit_records_identity": sha256_file(cfg.commit_records_source),
        "environment": environment, "checkpoints": checkpoints,
        "transition_audit": transition_audit, "expert_update_counts": update_counts,
        "expert_adaptation_optimizer": model.expert_bank.adaptation_metadata(),
        "stream_cursor": global_position, "arrival_cursor": arrival_position,
        "optimizer_step": optimizer_step,
        "observer_enabled": bool(observer_enabled),
        "observer_rows": int(observer.store.manifest["rows"]) if observer else 0,
        "replay_verification": replay_verification,
        "official_test_used": False, "router_used": False,
        "causal_sidecar": sidecar_report,
        "producer_identity": dict(producer),
        "checkpoint_producer_chain": checkpoint_lineage,
        "elapsed_seconds": time.time() - started,
    }
    if assignment_report is not None:
        manifest["assignment_controller"] = assignment_report
    atomic_json_dump(output / "manifest.json", manifest)
    atomic_json_dump(output / "progress.json", {
        "format": "mosaic_clip_release_efb_progress_v1",
        "status": manifest["status"], "pid": os.getpid(),
        "session": sessions, "arrival_cursor": arrival_position,
        "canonical_stream_cursor": global_position, "optimizer_step": optimizer_step,
        "observer_rows": manifest["observer_rows"],
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    _append_log(log_path, {"event": "run_end", **manifest})
    return manifest
