"""Canonical ImageNet-R adapter for the official clip_gcl list protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from PIL import Image
from torch.utils.data import Dataset


PROTOCOL_ID = "IMAGENET_R_GCL_LIST_V1"
PROTOCOL_IDENTITY_SHA256 = "8f53b17894c3e4720315cbb0030654be9d44c4df6affc2231f6db9c7a59fe9de"
TRAIN_MANIFEST_SHA256 = "5f0d897f03c01d50a1a0e3a1a598f437edb0648b370b920a5eb58c5c415cff50"
BENCHMARK_TEST_MANIFEST_SHA256 = "c9b609d3925e2ff4a3419d161e12d2288b7f0d68ee9d5f4eac605677f05c54a0"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _classes(path: Path, expected_wnids: list[str]) -> list[str]:
    rows: list[tuple[int, str, str]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split("\t")
        if len(fields) != 3:
            raise ValueError(f"{path}:{line_number}: expected class_id<TAB>WNID<TAB>class_name")
        class_id, wnid, class_name = int(fields[0]), fields[1], fields[2].strip()
        if not class_name:
            raise ValueError(f"{path}:{line_number}: empty class name")
        rows.append((class_id, wnid, class_name.replace("_", " ")))
    observed_wnids = [wnid for _class_id, wnid, _name in rows]
    if [class_id for class_id, _wnid, _name in rows] != list(range(len(rows))):
        raise ValueError("ImageNet-R class mapping must use contiguous class IDs")
    if observed_wnids != expected_wnids:
        raise ValueError("ImageNet-R class mapping differs from sorted audited WNIDs")
    return [name for _class_id, _wnid, name in rows]


def _manifest_rows(path: Path, root: Path, expected_wnids: list[str]) -> list[dict[str, Any]]:
    wnid_to_id = {wnid: class_id for class_id, wnid in enumerate(expected_wnids)}
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.rsplit(maxsplit=1)
        if len(fields) != 2:
            raise ValueError(f"{path}:{line_number}: malformed list row")
        relative_path, label_text = fields
        parts = Path(relative_path).parts
        if len(parts) < 3 or parts[0] != "imagenet-r" or parts[1] not in wnid_to_id:
            raise ValueError(f"{path}:{line_number}: path is outside the audited raw pool")
        class_id = int(label_text)
        if class_id != wnid_to_id[parts[1]]:
            raise ValueError(f"{path}:{line_number}: label differs from sorted-WNID mapping")
        if not (root / relative_path).is_file():
            raise FileNotFoundError(root / relative_path)
        rows.append({"sample_id": relative_path, "class_id": class_id})
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError(f"{path}: duplicate sample path")
    return rows


class ImageNetRManifestDataset(Dataset):
    def __init__(self, root: Path, rows: list[dict[str, Any]], class_names: list[str], transform=None):
        self.root = Path(root)
        self.rows = list(rows)
        self.targets = [int(row["class_id"]) for row in self.rows]
        self.classes = list(class_names)
        self.transform = transform
        self.sample_ids = [str(row["sample_id"]) for row in self.rows]
        if sorted(set(self.targets)) != list(range(len(self.classes))):
            raise ValueError("ImageNet-R split/class-name index mismatch")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[int(index)]
        path = self.root / str(row["sample_id"])
        with Image.open(path) as source:
            image = source.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(row["class_id"]), int(index)


def get_imagenet_r_for_gcl(cfg, is_train: bool, clip_transform):
    """Load clip_gcl's fixed train/val lists; never synthesize a split.

    ``train_list.txt`` is the complete training split and ``val_list.txt`` is
    the Official TEST split. This loader does not consume retired HPO
    FIT/VAL lists and has no directory-scan or random-split fallback.
    """

    if str(cfg.get("imagenetr_split_source", "")).lower() != "list":
        raise RuntimeError(
            "IMAGENETR_BLOCKED_PROTOCOL_IDENTITY: imagenetr_split_source must be explicitly 'list'"
        )
    protocol_path = Path(str(cfg.imagenetr_protocol_manifest)).resolve()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("status") != "PROTOCOL_IDENTITY_CONFIRMED":
        raise RuntimeError("IMAGENETR_BLOCKED_PROTOCOL_IDENTITY: protocol Gate is not confirmed")
    if protocol.get("protocol_id") != PROTOCOL_ID:
        raise RuntimeError("ImageNet-R protocol ID differs from the canonical GCL protocol")
    if protocol.get("protocol_identity_sha256") != PROTOCOL_IDENTITY_SHA256:
        raise RuntimeError("ImageNet-R protocol identity hash differs from the canonical value")
    if protocol.get("selected_source") != "list":
        raise RuntimeError("ImageNet-R protocol source must be list")

    root = Path(str(cfg.dataset_root)).expanduser().resolve()
    class_path = root / "imagenet_R_classes.txt"
    wnids = [str(value) for value in protocol["class_mapping"]["wnids"]]
    if len(wnids) != int(cfg.num_classes) or wnids != sorted(wnids):
        raise ValueError("ImageNet-R protocol must contain 200 sorted WNIDs")
    if _sha256(class_path) != protocol["class_mapping"]["sha256"]:
        raise RuntimeError("ImageNet-R class mapping hash differs from protocol metadata")
    class_names = _classes(class_path, wnids)

    if is_train:
        if str(cfg.get("imagenetr_development_role", "")).lower() != "official_train":
            raise RuntimeError(
                "IMAGENETR_BLOCKED_DEVELOPMENT_ROLE: expected official_train"
            )
        manifest_path = root / "train_list.txt"
        expected_hash = TRAIN_MANIFEST_SHA256
        expected_rows = 24000
    else:
        if str(cfg.get("imagenetr_benchmark_access_role", "")) != "formal_evaluation":
            raise RuntimeError(
                "IMAGENETR_BENCHMARK_TEST_ACCESS_BLOCKED: use a frozen formal-evaluation config"
            )
        manifest_path = root / "val_list.txt"
        expected_hash = BENCHMARK_TEST_MANIFEST_SHA256
        expected_rows = 6000
    if _sha256(manifest_path) != expected_hash:
        raise RuntimeError("ImageNet-R manifest hash differs from the canonical value")
    rows = _manifest_rows(manifest_path, root, wnids)
    if len(rows) != expected_rows:
        raise RuntimeError("ImageNet-R manifest row count differs from the canonical value")
    return ImageNetRManifestDataset(root, rows, class_names, transform=clip_transform), class_names
