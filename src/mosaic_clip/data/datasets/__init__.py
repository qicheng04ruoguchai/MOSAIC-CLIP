from .cifar100 import GCLDatasetWrapper, get_dataset_for_gcl as get_cifar100_for_gcl
from .imagenet_r import ImageNetRManifestDataset, get_imagenet_r_for_gcl


def get_dataset_for_gcl(cfg, is_train: bool, clip_transform):
    dataset = str(cfg.dataset).lower().replace("_", "-")
    if dataset in {"cifar100", "cifar-100"}:
        return get_cifar100_for_gcl(cfg, is_train, clip_transform)
    if dataset in {"imagenet-r", "imagenetr"}:
        return get_imagenet_r_for_gcl(cfg, is_train, clip_transform)
    raise ValueError(f"unsupported canonical GCL dataset: {cfg.dataset!r}")


__all__ = [
    "GCLDatasetWrapper", "ImageNetRManifestDataset", "get_cifar100_for_gcl",
    "get_imagenet_r_for_gcl", "get_dataset_for_gcl",
]
