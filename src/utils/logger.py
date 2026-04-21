"""日志与 TensorBoard 写入工具。"""

from __future__ import annotations

import logging
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter


def build_logger(log_dir: str | Path) -> logging.Logger:
    """创建同时输出到控制台和文件的 logger。"""
    output_dir = Path(log_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("vit_depth_merge")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(output_dir / "train.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def build_tensorboard_writer(enabled: bool, log_dir: str | Path) -> SummaryWriter | None:
    """根据开关创建 TensorBoard writer。"""
    if not enabled:
        return None
    return SummaryWriter(log_dir=str(Path(log_dir) / "tensorboard"))
