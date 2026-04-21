"""压缩前后 A/B 对比评测入口。"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import torch

from src.data.datasets import build_cifar10_dataloaders
from src.engine.evaluator import evaluate_classifier
from src.engine.trainer import train_classifier
from src.merge.intermediate_builder import build_intermediate_model
from src.merge.layer_partition_dp import partition_layers_dp
from src.models.vit_factory import build_vit_from_config
from src.utils.config import build_config
from src.utils.io import capture_pip_freeze, create_experiment_dir, dump_json, dump_yaml, get_git_hash
from src.utils.logger import build_logger, build_tensorboard_writer
from src.utils.seed import set_global_seed


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="压缩前后模型效果对比评测")
    parser.add_argument(
        "--config",
        nargs="+",
        required=True,
        help="按顺序传入配置文件路径，后者覆盖前者。",
    )
    parser.add_argument(
        "--baseline-ckpt",
        type=str,
        default="",
        help="深层基线模型 A 的 checkpoint 路径；若不传则从配置 compare.baseline_ckpt 读取。",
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


def _count_trainable_params(model: torch.nn.Module) -> int:
    """统计可训练参数量。"""
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


@torch.no_grad()
def _measure_latency_ms(
    model: torch.nn.Module,
    device: torch.device,
    image_size: int,
    repeat: int = 20,
    warmup: int = 5,
) -> float:
    """用随机输入估计单次前向延迟（毫秒）。"""
    model = model.to(device).eval()
    sample = torch.randn(1, 3, image_size, image_size, device=device)

    for _ in range(warmup):
        _ = model(sample)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    start = time.perf_counter()
    for _ in range(repeat):
        _ = model(sample)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    end = time.perf_counter()
    return (end - start) * 1000.0 / max(repeat, 1)


def _eval_with_stats(
    name: str,
    model: torch.nn.Module,
    val_loader,
    device: torch.device,
    image_size: int,
    enable_latency: bool,
) -> dict[str, float | int | str]:
    """评估模型并输出统一统计字段。"""
    metrics = evaluate_classifier(model=model, data_loader=val_loader, device=device)
    row: dict[str, float | int | str] = {
        "model": name,
        "val_acc": round(float(metrics["acc"]), 6),
        "val_loss": round(float(metrics["loss"]), 6),
        "params": int(_count_trainable_params(model)),
    }
    if enable_latency:
        row["latency_ms"] = round(_measure_latency_ms(model, device, image_size=image_size), 4)
    return row


def _to_markdown_table(rows: list[dict[str, float | int | str]]) -> str:
    """将结果行转换为 Markdown 表格文本。"""
    has_latency = "latency_ms" in rows[0]
    header = (
        "| Model | Val Acc | Val Loss | Params | Latency(ms) |\n"
        "|---|---:|---:|---:|---:|\n"
        if has_latency
        else "| Model | Val Acc | Val Loss | Params |\n|---|---:|---:|---:|\n"
    )
    lines = []
    for row in rows:
        if has_latency:
            lines.append(
                f"| {row['model']} | {row['val_acc']:.6f} | {row['val_loss']:.6f} | {row['params']} | {row['latency_ms']:.4f} |"
            )
        else:
            lines.append(
                f"| {row['model']} | {row['val_acc']:.6f} | {row['val_loss']:.6f} | {row['params']} |"
            )
    return header + "\n".join(lines) + "\n"


def _train_and_eval_best(
    name: str,
    model: torch.nn.Module,
    train_loader,
    val_loader,
    config: dict[str, Any],
    device: torch.device,
    checkpoint_dir: Path,
    logger,
    writer=None,
) -> dict[str, float | int | str]:
    """训练模型后加载最佳权重并返回评估统计。"""
    train_classifier(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=int(config["epochs"]),
        lr=float(config["lr"]),
        weight_decay=float(config["weight_decay"]),
        logger=logger,
        checkpoint_dir=checkpoint_dir,
        writer=writer,
    )

    best_ckpt = checkpoint_dir / "best_model.pt"
    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    return _eval_with_stats(
        name=name,
        model=model,
        val_loader=val_loader,
        device=device,
        image_size=int(config["image_size"]),
        enable_latency=bool(config.get("enable_latency", False)),
    )


def main() -> None:
    """主流程：评估 A、A'（no-ft / ft）、B（scratch）。"""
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
    deep_model = build_vit_from_config(config["model"]["deep"]).to(device)
    shallow_model = build_vit_from_config(config["model"]["shallow"]).to(device)

    compare_cfg = config.get("compare", {})
    baseline_ckpt = args.baseline_ckpt or compare_cfg.get("baseline_ckpt", "")
    if not baseline_ckpt:
        raise ValueError("请通过 --baseline-ckpt 或 compare.baseline_ckpt 提供 A 的 checkpoint 路径。")
    deep_model.load_state_dict(torch.load(baseline_ckpt, map_location=device))

    image_size = int(config["data"]["image_size"])
    enable_latency = bool(compare_cfg.get("enable_latency", False))

    # A: 压缩前深层模型
    row_a = _eval_with_stats(
        name="A_pre_compress",
        model=deep_model,
        val_loader=val_loader,
        device=device,
        image_size=image_size,
        enable_latency=enable_latency,
    )

    # A': 压缩后（无微调）
    layer_importance = config["merge"].get("layer_importance")
    if layer_importance is None:
        layer_importance = [1.0 for _ in range(len(deep_model.encoder_layers))]
    target_depth = int(config["merge"]["target_depth"])
    partition = partition_layers_dp(
        layer_importance=layer_importance,
        target_groups=target_depth,
        cost_mode=str(config["merge"].get("cost_mode", "variance")),
    )
    compressed_model = build_intermediate_model(
        deep_model=deep_model,
        groups=partition.groups,
        layer_importance=layer_importance,
        mode="param_average",
    ).to(device)
    row_a_prime_no_ft = _eval_with_stats(
        name="A_prime_post_compress_no_ft",
        model=compressed_model,
        val_loader=val_loader,
        device=device,
        image_size=image_size,
        enable_latency=enable_latency,
    )

    # A': 压缩后微调
    finetune_cfg = {
        "epochs": int(compare_cfg.get("finetune_epochs", config["train"]["epochs"])),
        "lr": float(compare_cfg.get("finetune_lr", config["train"]["lr"])),
        "weight_decay": float(compare_cfg.get("finetune_weight_decay", config["train"]["weight_decay"])),
        "image_size": image_size,
        "enable_latency": enable_latency,
    }
    row_a_prime_ft = _train_and_eval_best(
        name="A_prime_post_compress_plus_ft",
        model=compressed_model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=finetune_cfg,
        device=device,
        checkpoint_dir=experiment_dir / "checkpoints" / "a_prime_ft",
        logger=logger,
        writer=writer,
    )

    # B: 同深度浅层模型从头训练
    scratch_cfg = {
        "epochs": int(compare_cfg.get("scratch_epochs", finetune_cfg["epochs"])),
        "lr": float(compare_cfg.get("scratch_lr", finetune_cfg["lr"])),
        "weight_decay": float(compare_cfg.get("scratch_weight_decay", finetune_cfg["weight_decay"])),
        "image_size": image_size,
        "enable_latency": enable_latency,
    }
    row_b = _train_and_eval_best(
        name="B_scratch_same_depth",
        model=shallow_model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=scratch_cfg,
        device=device,
        checkpoint_dir=experiment_dir / "checkpoints" / "b_scratch",
        logger=logger,
        writer=writer,
    )

    rows = [row_a, row_a_prime_no_ft, row_a_prime_ft, row_b]
    summary = {
        "baseline_ckpt": str(Path(baseline_ckpt).resolve()),
        "groups": partition.groups,
        "dp_cost": float(partition.dp_table[-1, -1]),
        "results": rows,
    }
    dump_json(summary, experiment_dir / "ab_comparison.json")
    (experiment_dir / "ab_comparison.md").write_text(_to_markdown_table(rows), encoding="utf-8")

    logger.info("A/B 对比评估完成，结果已保存到 %s", experiment_dir)
    if writer is not None:
        writer.close()


if __name__ == "__main__":
    main()
