"""可配置深度的简化 ViT 实现。

该实现用于“不同深度 ViT 合并”实验框架，重点是：
1. 支持自定义 Encoder 深度，方便构造 A(深) 与 B(浅)；
2. 提供中间层特征提取，支持层组特征对齐；
3. 参数结构与标准 ViT 类似，便于进行语义子块划分。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass
class ViTConfig:
    """ViT 结构配置。"""

    image_size: int
    patch_size: int
    in_channels: int
    embed_dim: int
    depth: int
    num_heads: int
    mlp_ratio: float
    num_classes: int
    dropout: float


class EncoderBlock(nn.Module):
    """单个 Transformer Encoder Block。"""

    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        hidden_dim = int(embed_dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        """执行标准残差结构：x + MHSA + MLP。"""
        attn_input = self.norm1(x)
        attn_output, _ = self.attn(attn_input, attn_input, attn_input, need_weights=False)
        x = x + attn_output
        x = x + self.mlp(self.norm2(x))
        return x


class SimpleViTClassifier(nn.Module):
    """可配置深度的 ViT 分类器。"""

    def __init__(self, config: ViTConfig) -> None:
        super().__init__()
        if config.image_size % config.patch_size != 0:
            raise ValueError("image_size 必须能被 patch_size 整除。")

        self.config = config
        self.patch_embed = nn.Conv2d(
            in_channels=config.in_channels,
            out_channels=config.embed_dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
        )

        num_patches = (config.image_size // config.patch_size) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, config.embed_dim))
        self.pos_drop = nn.Dropout(config.dropout)

        self.encoder_layers = nn.ModuleList(
            [
                EncoderBlock(
                    embed_dim=config.embed_dim,
                    num_heads=config.num_heads,
                    mlp_ratio=config.mlp_ratio,
                    dropout=config.dropout,
                )
                for _ in range(config.depth)
            ]
        )
        self.norm = nn.LayerNorm(config.embed_dim)
        self.head = nn.Linear(config.embed_dim, config.num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        """初始化参数，避免默认初始化导致训练不稳定。"""
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.constant_(self.head.bias, 0.0)

    def forward_tokens(self, images: Tensor) -> Tensor:
        """将图像映射到 token 序列（含 cls token）。"""
        x = self.patch_embed(images)  # [B, C, H', W']
        x = x.flatten(2).transpose(1, 2)  # [B, N, C]

        batch_size = x.shape[0]
        cls_token = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        return x

    def forward_features(self, images: Tensor, return_all_hidden: bool = False) -> Tensor | list[Tensor]:
        """前向到 Encoder 输出，可选返回全部中间隐藏状态。"""
        x = self.forward_tokens(images)
        hidden_states: list[Tensor] = []
        for layer in self.encoder_layers:
            x = layer(x)
            if return_all_hidden:
                hidden_states.append(x)
        x = self.norm(x)
        if return_all_hidden:
            return hidden_states
        return x

    def forward(self, images: Tensor) -> Tensor:
        """标准分类前向。"""
        features = self.forward_features(images, return_all_hidden=False)
        cls_feature = features[:, 0]
        return self.head(cls_feature)
