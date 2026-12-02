"""Read-only EFB trajectory observer with exact deterministic-input replay."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
from torch import Tensor

from mosaic_clip.utils.artifacts import LayeredCacheStore, atomic_json_dump, sha256_json


def tensor_sha256(value: Tensor) -> str:
    contiguous = value.detach().to(device="cpu").contiguous()
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(str(tuple(contiguous.shape)).encode("ascii"))
    digest.update(contiguous.numpy().tobytes(order="C"))
    return digest.hexdigest()


@dataclass(frozen=True)
class TrajectoryBatchState:
    session_id: int
    batch_id: int
    stream_position: int
    optimizer_step: int
    owner_map_version: str
    r0_statistics_version: str
    update_semantics: str = "pre_update"


class TrajectoryObserver:
    """Writes detached metadata only; it never forwards models or touches RNG."""

    FORMAT = "mosaic_clip_efb_trajectory_observer_v1"

    def __init__(
        self,
        root: str | Path,
        *,
        identity: Mapping[str, Any],
        class_index: Sequence[int],
        expert_index: Sequence[int],
        transform_replay_identity: Mapping[str, Any],
    ) -> None:
        self.root = Path(root)
        self.transform_replay_identity = dict(transform_replay_identity)
        self.identity = dict(identity)
        expected_transform = sha256_json(self.transform_replay_identity)
        if self.identity.get("transform_replay_identity") != expected_transform:
            raise ValueError("trajectory transform replay identity mismatch")
        self.store = LayeredCacheStore(
            self.root,
            namespace="TRAIN",
            layer="stream_ledger",
            identity=self.identity,
            feature_schema=(
                "sample_id", "stream_position", "session_id", "batch_id",
                "position_in_batch", "label", "exposed_class_mask",
                "active_expert_mask", "current_owner", "optimizer_step",
                "input_sha256",
            ),
            class_index=class_index,
            expert_index=expert_index,
            dtype="mixed",
        )
        self.events_path = self.root / "TRAIN" / "stream_ledger" / "events.json"
        if self.events_path.is_file():
            payload = json.loads(self.events_path.read_text(encoding="utf-8"))
            if payload.get("format") != self.FORMAT:
                raise ValueError("unsupported trajectory event format")
            self.events = list(payload["events"])
        else:
            self.events: list[dict[str, Any]] = []
            self._flush_events()

    def _flush_events(self) -> None:
        atomic_json_dump(
            self.events_path,
            {
                "format": self.FORMAT,
                "transform_replay_identity": self.transform_replay_identity,
                "events": self.events,
            },
        )

    def record_event(self, event: str, **metadata: Any) -> None:
        self.events.append({"event": str(event), **metadata})
        self._flush_events()

    @torch.no_grad()
    def record_batch(
        self,
        *,
        images: Tensor,
        sample_ids: Tensor,
        labels: Tensor,
        state: TrajectoryBatchState,
        exposed_class_mask: Tensor,
        active_expert_mask: Tensor,
        current_owner: Tensor,
    ) -> None:
        batch = int(images.shape[0])
        if sample_ids.shape != (batch,) or labels.shape != (batch,):
            raise ValueError("trajectory sample_ids/labels must be [B]")
        if current_owner.shape != (batch,):
            raise ValueError("trajectory current_owner must be [B]")
        if state.update_semantics not in {
            "pre_update", "post_update", "pre_optimizer_post_partition_observation"
        }:
            raise ValueError("trajectory update semantics must be explicit")
        hashes = [tensor_sha256(images[row]) for row in range(batch)]
        exposed = exposed_class_mask.detach().cpu().bool()
        active = active_expert_mask.detach().cpu().bool()
        if exposed.ndim == 1:
            exposed = exposed.reshape(1, -1).expand(batch, -1).clone()
        if active.ndim == 1:
            active = active.reshape(1, -1).expand(batch, -1).clone()
        if exposed.ndim != 2 or exposed.shape[0] != batch:
            raise ValueError("trajectory exposed_class_mask must be [C] or [B,C]")
        if active.ndim != 2 or active.shape[0] != batch:
            raise ValueError("trajectory active_expert_mask must be [E] or [B,E]")
        payload = {
            "sample_id": sample_ids.detach().cpu().long(),
            "stream_position": torch.arange(
                int(state.stream_position), int(state.stream_position) + batch,
                dtype=torch.long,
            ),
            "session_id": torch.full((batch,), int(state.session_id), dtype=torch.int16),
            "batch_id": torch.full((batch,), int(state.batch_id), dtype=torch.int32),
            "position_in_batch": torch.arange(batch, dtype=torch.int16),
            "label": labels.detach().cpu().long(),
            "exposed_class_mask": exposed,
            "active_expert_mask": active,
            "current_owner": current_owner.detach().cpu().long(),
            "owner_map_version": [str(state.owner_map_version)] * batch,
            "r0_statistics_version": [str(state.r0_statistics_version)] * batch,
            "optimizer_step": torch.full((batch,), int(state.optimizer_step), dtype=torch.long),
            "update_semantics": [state.update_semantics] * batch,
            "input_sha256": hashes,
        }
        self.store.write_shard(payload, rows=batch)

    def finalize(self) -> None:
        self.store.finalize(shape=(int(self.store.manifest["rows"]),))
        self.record_event("observer_finalized", rows=int(self.store.manifest["rows"]))

    def verify_replay(
        self,
        replay: Callable[[int], Tensor],
        *,
        limit: int = 8,
    ) -> dict[str, Any]:
        checked = 0
        for shard in self.store.iter_shards():
            for sample_id, expected in zip(shard["sample_id"].tolist(), shard["input_sha256"]):
                actual = tensor_sha256(replay(int(sample_id)))
                if actual != expected:
                    raise AssertionError(
                        f"trajectory replay differs for sample_id={sample_id}: {actual} != {expected}"
                    )
                checked += 1
                if checked >= int(limit):
                    return {"checked": checked, "exact": True}
        return {"checked": checked, "exact": True}
