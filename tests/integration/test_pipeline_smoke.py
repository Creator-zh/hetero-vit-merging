"""合并管线冒烟测试。"""

import torch

from src.merge.pipeline import run_depth_merge_pipeline
from src.models.vit_factory import build_vit_from_config


def test_pipeline_outputs_expected_depth() -> None:
    """验证 A->A'->融合 后模型深度符合目标深度。"""
    deep_cfg = {
        "image_size": 32,
        "patch_size": 4,
        "in_channels": 3,
        "embed_dim": 64,
        "depth": 6,
        "num_heads": 4,
        "mlp_ratio": 2.0,
        "num_classes": 10,
        "dropout": 0.0,
    }
    shallow_cfg = {
        "image_size": 32,
        "patch_size": 4,
        "in_channels": 3,
        "embed_dim": 64,
        "depth": 3,
        "num_heads": 4,
        "mlp_ratio": 2.0,
        "num_classes": 10,
        "dropout": 0.0,
    }

    deep_model = build_vit_from_config(deep_cfg)
    shallow_model = build_vit_from_config(shallow_cfg)
    merged, meta = run_depth_merge_pipeline(
        deep_model=deep_model,
        shallow_model=shallow_model,
        merge_cfg={"target_depth": 3, "cost_mode": "variance", "ot_alpha": 0.5},
        device=torch.device("cpu"),
    )

    assert len(merged.encoder_layers) == 3
    assert "groups" in meta
