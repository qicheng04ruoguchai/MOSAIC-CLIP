"""CIFAR-100 loader extracted without semantic changes.

Source:
``continual_clip/datasets.py`` lines 13-63, 217-231, and 354-365.
Only the CIFAR-100 branch reachable by the frozen Released entry point is retained.
"""

from __future__ import annotations

from torch.utils.data import Dataset
from continuum.datasets import CIFAR100


class GCLDatasetWrapper(Dataset):
    """Expose the exact ``(image, label, sample_id)`` GCL contract."""

    def __init__(self, continuum_dataset, class_names, transform=None):
        self.continuum_dataset = continuum_dataset
        self.class_names = class_names
        self.transform = transform
        if isinstance(continuum_dataset, Dataset) and hasattr(continuum_dataset, "targets") \
                and not hasattr(continuum_dataset, "get_data"):
            values = continuum_dataset.targets
            self.targets = values if isinstance(values, list) else list(values)
        elif hasattr(continuum_dataset, "dataset") and hasattr(continuum_dataset.dataset, "targets"):
            values = continuum_dataset.dataset.targets
            self.targets = values if isinstance(values, list) else list(values)
        else:
            labels = None
            if not hasattr(continuum_dataset, "_y") or continuum_dataset._y is None:
                loaded = continuum_dataset.get_data()
                if isinstance(loaded, tuple) and len(loaded) >= 2:
                    labels = loaded[1]
            if hasattr(continuum_dataset, "_y") and continuum_dataset._y is not None:
                labels = continuum_dataset._y
            elif labels is None and hasattr(continuum_dataset, "targets"):
                labels = continuum_dataset.targets
            if labels is None:
                raise AttributeError("Unable to resolve CIFAR-100 targets")
            self.targets = labels.tolist() if hasattr(labels, "tolist") else list(labels)
        self.classes = class_names

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        if hasattr(self.continuum_dataset, "dataset"):
            image, label = self.continuum_dataset.dataset[index]
        else:
            image, label = self.continuum_dataset[index]
        if self.transform is not None:
            image = self.transform(image)
        return image, int(label), int(index)


def get_dataset_for_gcl(cfg, is_train: bool, clip_transform):
    """Create the exact Continuum CIFAR-100 dataset used by frozen runs."""

    if str(cfg.dataset).lower() != "cifar100":
        raise ValueError("The public frozen protocol supports only CIFAR-100")
    dataset = CIFAR100(data_path=str(cfg.dataset_root), download=True, train=bool(is_train))
    class_names = dataset.dataset.classes
    return GCLDatasetWrapper(dataset, class_names, transform=clip_transform), class_names

