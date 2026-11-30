from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from torchvision import datasets, transforms

DATASET_STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "stl10": ((0.4467, 0.4398, 0.4066), (0.2603, 0.2566, 0.2713)),
    "svhn": ((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
    "food101": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}


@dataclass
class DataBundle:
    train: DataLoader
    validation: DataLoader
    test: DataLoader
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    num_classes: int = 10


class TransformedDataset(Dataset):
    """Share decoded dataset storage between training and evaluation views."""

    def __init__(self, dataset: Dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label = self.dataset[index]
        return self.transform(image), label


class DatasetRepository:
    """Load dataset metadata once and create reproducible loaders cheaply."""

    def __init__(self, name: str, root: Path, split_seed: int, download: bool = False):
        self.name = name
        self.root = root
        raw = ConcatDataset(_official_parts(name, root, None, download))
        self.train_dataset = TransformedDataset(raw, _transforms(name, True))
        self.eval_dataset = TransformedDataset(raw, _transforms(name, False))
        self.train_indices, self.validation_indices, self.test_indices = split_indices(
            len(self.eval_dataset), split_seed
        )
        self.mean, self.std = DATASET_STATS[name]

    def bundle(
        self,
        batch_size: int,
        workers: int,
        seed: int,
        fraction: float = 1.0,
    ) -> DataBundle:
        train_indices = fractional_indices(self.train_indices, fraction, seed)
        generator = torch.Generator().manual_seed(seed)
        common = {
            "batch_size": batch_size,
            "num_workers": workers,
            "pin_memory": torch.cuda.is_available(),
        }
        if workers > 0:
            # These loaders are intentionally short lived. Persistent workers
            # retain pipes/file descriptors across hundreds of experiment tasks
            # and can exhaust Linux RLIMIT_NOFILE.
            common.update(prefetch_factor=2)
        train_loader = DataLoader(
            Subset(self.train_dataset, train_indices),
            shuffle=True,
            generator=generator,
            drop_last=len(train_indices) >= batch_size,
            **common,
        )
        validation_loader = DataLoader(
            Subset(self.eval_dataset, self.validation_indices),
            shuffle=False,
            **common,
        )
        test_loader = DataLoader(
            Subset(self.eval_dataset, self.test_indices), shuffle=False, **common
        )
        return DataBundle(
            train_loader,
            validation_loader,
            test_loader,
            self.mean,
            self.std,
            101 if self.name == "food101" else 10,
        )


def _transforms(name: str, train: bool):
    mean, std = DATASET_STATS[name]
    size = 224 if name == "food101" else 32
    operations: list[Any] = [transforms.Resize((size, size))]
    if train:
        operations.append(transforms.RandomCrop(size, padding=4))
        if name != "svhn":
            operations.append(transforms.RandomHorizontalFlip())
    operations.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
    return transforms.Compose(operations)


def _official_parts(name: str, root: Path, transform, download: bool) -> list[Dataset]:
    if name == "cifar10":
        return [
            datasets.CIFAR10(root, train=True, transform=transform, download=download),
            datasets.CIFAR10(root, train=False, transform=transform, download=download),
        ]
    if name == "stl10":
        return [
            datasets.STL10(root, split="train", transform=transform, download=download),
            datasets.STL10(root, split="test", transform=transform, download=download),
        ]
    if name == "svhn":
        return [
            datasets.SVHN(root, split="train", transform=transform, download=download),
            datasets.SVHN(root, split="test", transform=transform, download=download),
        ]
    if name == "food101":
        return [
            datasets.Food101(root, split=split, transform=transform, download=download)
            for split in ("train", "test")
        ]
    raise ValueError(f"Unknown dataset: {name}")


def download_dataset(name: str, root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    _official_parts(name, root, _transforms(name, train=False), download=True)


def split_indices(
    length: int, split_seed: int
) -> tuple[list[int], list[int], list[int]]:
    generator = torch.Generator().manual_seed(split_seed)
    indices = torch.randperm(length, generator=generator).tolist()
    train_end = int(0.70 * length)
    validation_end = train_end + int(0.10 * length)
    return (
        indices[:train_end],
        indices[train_end:validation_end],
        indices[validation_end:],
    )


def fractional_indices(indices: list[int], fraction: float, seed: int) -> list[int]:
    if fraction >= 1.0:
        return list(indices)
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(indices), generator=generator).tolist()
    count = max(1, round(len(indices) * fraction))
    return [indices[position] for position in order[:count]]


def make_data_bundle(
    name: str,
    root: Path,
    batch_size: int,
    workers: int,
    seed: int,
    split_seed: int,
    fraction: float = 1.0,
    download: bool = False,
) -> DataBundle:
    repository = DatasetRepository(name, root, split_seed, download)
    return repository.bundle(batch_size, workers, seed, fraction)
