#!/usr/bin/env python3
"""Verify the fixed clip_gcl ImageNet-R train/Official-TEST protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

EXPECTED = {
    "classes": ("imagenet_R_classes.txt", 200, "5e280b6eb4246282f3a10554b7c781a176e5962c5b48b24931796e8f55bd2fd2"),
    "train": ("train_list.txt", 24000, "5f0d897f03c01d50a1a0e3a1a598f437edb0648b370b920a5eb58c5c415cff50"),
    "official_test": ("val_list.txt", 6000, "c9b609d3925e2ff4a3419d161e12d2288b7f0d68ee9d5f4eac605677f05c54a0"),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_manifest(path: Path, root: Path, wnid_to_id: dict[str, int]) -> set[str]:
    rows: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.rsplit(maxsplit=1)
        if len(fields) != 2:
            raise ValueError(f"{path}:{line_number}: malformed row")
        relative, label_text = fields
        parts = Path(relative).parts
        if len(parts) < 3 or parts[0] != "imagenet-r":
            raise ValueError(f"{path}:{line_number}: path outside official raw root")
        if int(label_text) != wnid_to_id.get(parts[1]):
            raise ValueError(f"{path}:{line_number}: label/WNID mismatch")
        if relative in rows:
            raise ValueError(f"{path}:{line_number}: duplicate path")
        if not (root / relative).is_file():
            raise FileNotFoundError(root / relative)
        rows.add(relative)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.data_root.expanduser().resolve()

    observed_hashes = {}
    for role, (filename, expected_rows, expected_hash) in EXPECTED.items():
        path = root / filename
        observed_hash = sha256_file(path)
        if observed_hash != expected_hash:
            raise RuntimeError(f"{role} manifest hash mismatch: {observed_hash}")
        rows = len(path.read_text(encoding="utf-8").splitlines())
        if rows != expected_rows:
            raise RuntimeError(f"{role} row count mismatch: {rows}")
        observed_hashes[role] = observed_hash

    class_fields = [line.split("\t") for line in (root / EXPECTED["classes"][0]).read_text(encoding="utf-8").splitlines()]
    if [int(row[0]) for row in class_fields] != list(range(200)):
        raise RuntimeError("class IDs are not contiguous")
    wnids = [row[1] for row in class_fields]
    if wnids != sorted(wnids):
        raise RuntimeError("class WNIDs are not sorted")
    wnid_to_id = {wnid: class_id for class_id, wnid in enumerate(wnids)}

    train = parse_manifest(root / EXPECTED["train"][0], root, wnid_to_id)
    official_test = parse_manifest(root / EXPECTED["official_test"][0], root, wnid_to_id)
    if train & official_test:
        raise RuntimeError(f"train/Official TEST path overlap: {len(train & official_test)}")

    payload = {
        "status": "PASS",
        "protocol": "IMAGENET_R_GCL_LIST_V1",
        "source_semantics": "clip_gcl fixed train_list.txt / val_list.txt",
        "train_rows": len(train),
        "official_test_rows": len(official_test),
        "path_overlap": 0,
        "random_split": False,
        "hashes": observed_hashes,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
