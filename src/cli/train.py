"""训练与合并实验命令入口。"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from src.data.datasets import build_cifar10_dataloaders
from src.engine.trainer import train_classifier
from src.merge.pipeline import run_depth_merge_pipeline
from src.models.vit_factory import build_vit_from_config
from src.utils.config import build_config
from src.utils.io import capture_pip_freeze, create_experiment_dir, dump_json, dump_yaml, get_git_hash
from src.utils.logger import build_logger, build_tensorboard_writer
from src.utils.seed import set_global_seed


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="不同深度 ViT 合并训练入口")
    parser.add_argument(
        "--config",
        nargs="+",
        required=True,
        help="按顺序传入配置文件路径，后者覆盖前者。",
    )
    return parser.parse_args()


def _prepare_experiment(config: dict[str, Any]) -> tuple[Path, torch.device]:
    """准备实验目录、日志与设备信息。"""
    experiment_dir = create_experiment_dir(
        root=config["runtime"]["experiment_root"],
        experiment_name=config["runtime"]["experiment_name"],
    )
    device = torch.device(config["runtime"]["device"] if torch.cuda.is_available() else "cpu")

    dump_yaml(config, experiment_dir / "merged_config.yaml")
    dump_json({"git_hash": get_git_hash()}, experiment_dir / "meta.json")
    capture_pip_freeze(experiment_dir / "requirements_snapshot.txt")
    return experiment_dir, device


def main() -> None:
    """主函数：构建模型、执行合并、训练并评估。"""
    args = parse_args()
    config = build_config(args.config)
    set_global_seed(int(config["runtime"]["seed"]))

    experiment_dir, device = _prepare_experiment(config)
    logger = build_logger(experiment_dir)
    writer = build_tensorboard_writer(
        enabled=bool(config["runtime"].get("use_tensorboard", True)),
        log_dir=experiment_dir,
    )

    train_loader, val_loader = build_cifar10_dataloaders(config["data"])

    # 构建深层模型 A 与浅层模型 B。
    deep_model = build_vit_from_config(config["model"]["deep"])
    shallow_model = build_vit_from_config(config["model"]["shallow"])

    fused_model, merge_meta = run_depth_merge_pipeline(
        deep_model=deep_model,
        shallow_model=shallow_model,
        merge_cfg=config["merge"],
        device=device,
    )
    dump_json(merge_meta, experiment_dir / "merge_meta.json")
    logger.info("layer_groups=%s dp_cost=%.6f", merge_meta["groups"], merge_meta["dp_cost"])

    metrics = train_classifier(
        model=fused_model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=int(config["train"]["epochs"]),
        lr=float(config["train"]["lr"]),
        weight_decay=float(config["train"]["weight_decay"]),
        logger=logger,
        checkpoint_dir=experiment_dir / "checkpoints",
        writer=writer,
    )
    dump_json(metrics, experiment_dir / "final_metrics.json")
    logger.info("训练完成，最佳验证准确率: %.4f", metrics["best_val_acc"])

    if writer is not None:
        writer.close()


if __name__ == "__main__":
    main()
