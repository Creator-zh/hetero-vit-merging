"""基线模型训练入口：仅训练深层模型 A。"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from src.data.datasets import build_cifar10_dataloaders
from src.engine.evaluator import evaluate_classifier
from src.engine.trainer import train_classifier
from src.models.vit_factory import build_vit_from_config
from src.utils.config import build_config
from src.utils.io import capture_pip_freeze, create_experiment_dir, dump_json, dump_yaml, get_git_hash
from src.utils.logger import build_logger, build_tensorboard_writer
from src.utils.seed import set_global_seed


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="训练深层基线模型 A")
    parser.add_argument(
        "--config",
        nargs="+",
        required=True,
        help="按顺序传入配置文件路径，后者覆盖前者。",
    )
    return parser.parse_args()


def _prepare_experiment(config: dict[str, Any]) -> tuple[Path, torch.device]:
    """准备实验目录、元信息与设备。"""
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
    """主函数：训练 A 并导出可供压缩评估使用的 checkpoint。"""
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
    model_a = build_vit_from_config(config["model"]["deep"])

    train_classifier(
        model=model_a,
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

    best_ckpt_path = experiment_dir / "checkpoints" / "best_model.pt"
    model_a.load_state_dict(torch.load(best_ckpt_path, map_location=device))
    final_metrics = evaluate_classifier(model=model_a, data_loader=val_loader, device=device)

    artifact_info = {
        "baseline_model": "A",
        "best_checkpoint": str(best_ckpt_path.resolve()),
        "val_metrics": final_metrics,
    }
    dump_json(artifact_info, experiment_dir / "baseline_artifacts.json")
    logger.info("基线模型训练完成。best_ckpt=%s val_acc=%.4f", best_ckpt_path, final_metrics["acc"])

    if writer is not None:
        writer.close()


if __name__ == "__main__":
    main()
