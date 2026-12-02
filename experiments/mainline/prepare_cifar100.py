from __future__ import annotations

import argparse
from types import SimpleNamespace

from mosaic_clip.data.datasets.cifar100 import get_dataset_for_gcl


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download or validate CIFAR-100 without copying raw data into the repository."
    )
    parser.add_argument("--data-root", required=True)
    args = parser.parse_args()
    cfg = SimpleNamespace(dataset="cifar100", dataset_root=args.data_root)
    train, _ = get_dataset_for_gcl(cfg, is_train=True, clip_transform=None)
    test, _ = get_dataset_for_gcl(cfg, is_train=False, clip_transform=None)
    print(f"CIFAR100_READY train={len(train)} test={len(test)} root={args.data_root}")


if __name__ == "__main__":
    main()
