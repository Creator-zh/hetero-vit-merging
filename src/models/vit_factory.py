"""ViT 模型工厂。"""

from __future__ import annotations

from typing import Any

from src.models.simple_vit import SimpleViTClassifier, ViTConfig


def build_vit_from_config(model_cfg: dict[str, Any]) -> SimpleViTClassifier:
    """从配置字典构建 ViT 模型。"""
    config = ViTConfig(
        image_size=int(model_cfg["image_size"]),
        patch_size=int(model_cfg["patch_size"]),
        in_channels=int(model_cfg["in_channels"]),
        embed_dim=int(model_cfg["embed_dim"]),
        depth=int(model_cfg["depth"]),
        num_heads=int(model_cfg["num_heads"]),
        mlp_ratio=float(model_cfg["mlp_ratio"]),
        num_classes=int(model_cfg["num_classes"]),
        dropout=float(model_cfg.get("dropout", 0.0)),
    )
    return SimpleViTClassifier(config)
