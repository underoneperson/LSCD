"""CIFAR-100 data pipeline with a sealed, stratified 45k/5k train/val split."""
from __future__ import annotations

import hashlib

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


class NpyCIFAR100(Dataset):
    """CIFAR-100 exported as HWC uint8 .npy arrays (HF mirror pipeline)."""

    def __init__(self, root, split: str, transform):
        root = Path(root)
        self.images = np.load(root / f"{split}_images.npy", mmap_mode="r")
        self.labels = np.load(root / f"{split}_labels.npy")
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = Image.fromarray(np.asarray(self.images[idx]))
        return self.transform(img), int(self.labels[idx])



def train_transform():
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])


def eval_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])


def stratified_split(targets, val_per_class: int, seed: int):
    targets = np.asarray(targets)
    rng = np.random.RandomState(seed)
    train_idx, val_idx = [], []
    for c in range(int(targets.max()) + 1):
        idx = np.where(targets == c)[0]
        rng.shuffle(idx)
        val_idx.extend(idx[:val_per_class].tolist())
        train_idx.extend(idx[val_per_class:].tolist())
    return np.array(sorted(train_idx)), np.array(sorted(val_idx))


def split_fingerprint(val_idx) -> str:
    return hashlib.sha256(np.asarray(val_idx, dtype=np.int64).tobytes()).hexdigest()[:16]


def build_datasets(data_root, split_seed: int = 2026, val_per_class: int = 50):
    root = Path(data_root)
    npy = root / "cifar100_hf"
    if (npy / "train_images.npy").exists() and (npy / "test_images.npy").exists():
        train_ds = NpyCIFAR100(npy, "train", train_transform())
        train_eval_ds = NpyCIFAR100(npy, "train", eval_transform())
        test_ds = NpyCIFAR100(npy, "test", eval_transform())
        targets = train_ds.labels
    else:
        root = str(data_root)
        train_ds = datasets.CIFAR100(root=root, train=True, download=True,
                                     transform=train_transform())
        # Same images, deterministic evaluation transform for the holdout split.
        train_eval_ds = datasets.CIFAR100(root=root, train=True, download=True,
                                          transform=eval_transform())
        test_ds = datasets.CIFAR100(root=root, train=False, download=True,
                                    transform=eval_transform())
        targets = train_ds.targets

    train_idx, val_idx = stratified_split(targets, val_per_class, split_seed)
    train_sub = Subset(train_ds, train_idx.tolist())
    val_sub = Subset(train_eval_ds, val_idx.tolist())
    return train_sub, val_sub, test_ds, train_idx, val_idx


def worker_init_fn(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    import random
    random.seed(seed)


def make_loaders(data_root, batch_size: int, workers: int, seed: int,
                 split_seed: int = 2026, val_per_class: int = 50):
    train_sub, val_sub, test_ds, train_idx, val_idx = build_datasets(
        data_root, split_seed, val_per_class)
    g = torch.Generator()
    g.manual_seed(seed)
    common = dict(num_workers=workers, pin_memory=True, worker_init_fn=worker_init_fn)
    train_loader = DataLoader(train_sub, batch_size=batch_size, shuffle=True,
                              drop_last=True, generator=g, **common)
    val_loader = DataLoader(val_sub, batch_size=batch_size, shuffle=False,
                            drop_last=False, **common)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             drop_last=False, **common)
    meta = {
        "train_size": len(train_sub),
        "val_size": len(val_sub),
        "test_size": len(test_ds),
        "split_seed": split_seed,
        "val_per_class": val_per_class,
        "split_fingerprint": split_fingerprint(val_idx),
    }
    return train_loader, val_loader, test_loader, meta
