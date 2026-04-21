"""不同深度 ViT 合并主流程。"""

from __future__ import annotations

from typing import Any

import torch

from src.merge.intermediate_builder import build_intermediate_model
from src.merge.layer_partition_dp import partition_layers_dp
from src.merge.ot_fusion import ot_fusion_entry
from src.models.simple_vit import SimpleViTClassifier


def run_depth_merge_pipeline(
    deep_model: SimpleViTClassifier,
    shallow_model: SimpleViTClassifier,
    merge_cfg: dict[str, Any],
    device: torch.device,
) -> tuple[SimpleViTClassifier, dict[str, Any]]:
    """执行 A -> A' -> fused 的流程，并返回融合模型与中间信息。"""
    deep_model.to(device)
    shallow_model.to(device)

    layer_importance = merge_cfg.get("layer_importance")
    if layer_importance is None:
        # 默认使用均匀重要性，便于先跑通主链路。
        layer_importance = [1.0 for _ in range(len(deep_model.encoder_layers))]

    target_depth = int(merge_cfg["target_depth"])
    cost_mode = str(merge_cfg.get("cost_mode", "variance"))

    partition = partition_layers_dp(
        layer_importance=layer_importance,
        target_groups=target_depth,
        cost_mode=cost_mode,
    )

    intermediate = build_intermediate_model(
        deep_model=deep_model,
        groups=partition.groups,
        layer_importance=layer_importance,
        mode="param_average",
    )

    alpha = float(merge_cfg.get("ot_alpha", 0.5))
    fused_model = ot_fusion_entry(
        model_a_prime=intermediate,
        model_b=shallow_model,
        alpha=alpha,
    )
    return fused_model, {"groups": partition.groups, "dp_cost": float(partition.dp_table[-1, -1])}
