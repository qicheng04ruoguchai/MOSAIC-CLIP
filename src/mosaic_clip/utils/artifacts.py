"""Portable artifact identity and atomic write helpers."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_json_dump(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.write_text(
        json.dumps(value, sort_keys=True, indent=2, default=str) + "\n", encoding="utf-8"
    )
    os.replace(temporary, destination)


def atomic_torch_save(path: str | Path, value: Any) -> None:
    import torch

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    torch.save(value, temporary)
    os.replace(temporary, destination)


def repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class CacheShard:
    index: int
    path: str
    rows: int
    sha256: str


class LayeredCacheStore:
    """Identity-rich atomic stream-ledger cache used by expert training.

    Extracted from the accepted cache implementation; only the reachable
    ``TRAIN/stream_ledger`` layer is retained in the public mainline.
    """

    FORMAT = "mosaic_clip_release_layered_cache_v1"

    def __init__(
        self,
        root: str | Path,
        *,
        namespace: str,
        layer: str,
        identity: Mapping[str, Any],
        feature_schema: Sequence[str] = (),
        class_index: Sequence[int] = (),
        expert_index: Sequence[int] = (),
        dtype: str = "mixed",
        shape: Sequence[int] = (),
        allow_test_write: bool = False,
    ) -> None:
        if str(namespace).upper() != "TRAIN" or str(layer) != "stream_ledger":
            raise ValueError("the public mainline cache accepts only TRAIN/stream_ledger")
        if allow_test_write:
            raise ValueError("TEST cache writes are not part of the public mainline")
        self.namespace = "TRAIN"
        self.layer = "stream_ledger"
        self.root = Path(root) / self.namespace / self.layer
        self.shard_root = self.root / "shards"
        self.manifest_path = self.root / "manifest.json"
        self.identity = dict(identity)
        requested = {
            "format": self.FORMAT,
            "schema_version": 1,
            "namespace": self.namespace,
            "layer": self.layer,
            "identity": self.identity,
            "identity_sha256": sha256_json(self.identity),
            "feature_schema": [str(value) for value in feature_schema],
            "class_index": [int(value) for value in class_index],
            "expert_index": [int(value) for value in expert_index],
            "dtype": str(dtype),
            "shape": [int(value) for value in shape],
            "creation_state": "in_progress",
            "shards": [],
            "rows": 0,
        }
        if self.manifest_path.is_file():
            existing = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            comparable_existing = dict(existing)
            comparable = (
                "format",
                "schema_version",
                "namespace",
                "layer",
                "identity",
                "feature_schema",
                "class_index",
                "expert_index",
                "dtype",
                "shape",
            )
            mismatches = [
                key
                for key in comparable
                if comparable_existing.get(key) != requested.get(key)
            ]
            if mismatches:
                raise ValueError("cache identity/schema mismatch: " + ", ".join(mismatches))
            self.manifest = existing
            self._verify_existing_shards()
        else:
            self.shard_root.mkdir(parents=True, exist_ok=True)
            self.manifest = requested
            atomic_json_dump(self.manifest_path, self.manifest)

    @property
    def complete(self) -> bool:
        return self.manifest.get("creation_state") == "complete"

    @property
    def next_shard_index(self) -> int:
        return len(self.manifest.get("shards", []))

    def _verify_existing_shards(self) -> None:
        for shard in self.manifest.get("shards", []):
            path = self.root / shard["path"]
            if not path.is_file() or sha256_file(path) != shard["sha256"]:
                raise ValueError(f"cache shard is missing or corrupt: {path}")

    def write_shard(self, payload: Mapping[str, Any], *, rows: int) -> CacheShard:
        if self.complete:
            raise RuntimeError("cannot append to a completed cache layer")
        if int(rows) <= 0:
            raise ValueError("cache shard rows must be positive")
        index = self.next_shard_index
        relative = Path("shards") / f"{index:06d}.pt"
        destination = self.root / relative
        atomic_torch_save(destination, dict(payload))
        descriptor = CacheShard(index, str(relative), int(rows), sha256_file(destination))
        self.manifest["shards"].append(asdict(descriptor))
        self.manifest["rows"] = int(self.manifest.get("rows", 0)) + int(rows)
        atomic_json_dump(self.manifest_path, self.manifest)
        return descriptor

    def finalize(self, *, shape: Sequence[int] | None = None) -> None:
        if shape is not None:
            self.manifest["shape"] = [int(value) for value in shape]
        self.manifest["creation_state"] = "complete"
        atomic_json_dump(self.manifest_path, self.manifest)

    def iter_shards(self, *, map_location: str = "cpu"):
        import torch

        for shard in self.manifest.get("shards", []):
            yield torch.load(
                self.root / shard["path"], map_location=map_location, weights_only=False
            )
