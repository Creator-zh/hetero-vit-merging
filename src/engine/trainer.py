"""训练流程实现。"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.engine.evaluator import evaluate_classifier


def train_classifier(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    logger: logging.Logger,
    checkpoint_dir: str | Path,
    writer=None,
) -> dict[str, float]:
    """执行标准分类训练并返回最佳验证指标。"""
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.to(device)

    best_acc = -1.0
    checkpoint_path = Path(checkpoint_dir) / "best_model.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_count = 0

        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for images, labels in progress:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            batch_size = images.size(0)
            running_loss += float(loss.item()) * batch_size
            running_count += batch_size
            progress.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = running_loss / max(running_count, 1)
        metrics = evaluate_classifier(model, val_loader, device)
        val_loss = metrics["loss"]
        val_acc = metrics["acc"]

        logger.info(
            "epoch=%d train_loss=%.4f val_loss=%.4f val_acc=%.4f",
            epoch,
            train_loss,
            val_loss,
            val_acc,
        )

        if writer is not None:
            writer.add_scalar("train/loss", train_loss, epoch)
            writer.add_scalar("val/loss", val_loss, epoch)
            writer.add_scalar("val/acc", val_acc, epoch)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), checkpoint_path)

    return {"best_val_acc": best_acc}
