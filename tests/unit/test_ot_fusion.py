"""OT 融合单元测试。"""

import torch

from src.merge.ot_fusion import ot_fusion_entry
from src.models.vit_factory import build_vit_from_config


def _build_vit_cfg(embed_dim: int, depth: int) -> dict[str, float | int]:
    """构建测试用 ViT 配置。"""
    return {
        "image_size": 32,
        "patch_size": 4,
        "in_channels": 3,
        "embed_dim": embed_dim,
        "depth": depth,
        "num_heads": 4,
        "mlp_ratio": 2.0,
        "num_classes": 10,
        "dropout": 0.0,
    }


def test_ot_fusion_supports_width_mismatch_with_projection() -> None:
    """验证 d_A != d_B 时，投影对齐路径可正常融合。"""
    model_a = build_vit_from_config(_build_vit_cfg(embed_dim=64, depth=3))
    model_b = build_vit_from_config(_build_vit_cfg(embed_dim=32, depth=3))

    fused = ot_fusion_entry(model_a_prime=model_a, model_b=model_b, alpha=0.5)
    sample = torch.randn(2, 3, 32, 32)
    logits = fused(sample)

    assert logits.shape == (2, 10)
    assert fused.config.embed_dim == 64


def test_ot_fusion_returns_transport_meta() -> None:
    """验证 OT 代价矩阵与运输计划可返回。"""
    model_a = build_vit_from_config(_build_vit_cfg(embed_dim=48, depth=4))
    model_b = build_vit_from_config(_build_vit_cfg(embed_dim=48, depth=2))

    fused, meta = ot_fusion_entry(
        model_a_prime=model_a,
        model_b=model_b,
        alpha=0.6,
        return_meta=True,
    )

    assert len(fused.encoder_layers) == 4
    assert meta.cost_matrix.shape == (4, 2)
    assert meta.transport_plan.shape == (4, 2)
    assert torch.isclose(meta.transport_plan.sum(), torch.tensor(1.0), atol=1e-4)
