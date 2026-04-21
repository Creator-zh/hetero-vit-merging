"""数据集构建工具。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def build_transforms(image_size: int, train: bool) -> transforms.Compose:
    """构建 CIFAR 场景常用的数据增强与标准化。"""
    normalize = transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2470, 0.2435, 0.2616),
    )
    if train:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )


def build_cifar10_dataloaders(data_cfg: dict[str, Any]) -> tuple[DataLoader, DataLoader]:
    """构建 CIFAR-10 训练/验证数据加载器。"""
    root = Path(data_cfg["root"]).expanduser()
    batch_size = int(data_cfg["batch_size"])
    num_workers = int(data_cfg.get("num_workers", 2))
    image_size = int(data_cfg["image_size"])

    train_set = datasets.CIFAR10(
        root=str(root),
        train=True,
        transform=build_transforms(image_size=image_size, train=True),
        download=True,
    )
    val_set = datasets.CIFAR10(
        root=str(root),
        train=False,
        transform=build_transforms(image_size=image_size, train=False),
        download=True,
    )

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader
