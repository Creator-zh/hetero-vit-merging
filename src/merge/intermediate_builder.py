"""构建中间模型 A'。"""

from __future__ import annotations

from copy import deepcopy
from typing import Literal

import torch
from torch import nn

from src.merge.group_compress import compress_group_by_param_average
from src.models.simple_vit import SimpleViTClassifier


def build_intermediate_model(
    deep_model: SimpleViTClassifier,
    groups: list[tuple[int, int]],
    layer_importance: list[float],
    mode: Literal["param_average"] = "param_average",
) -> SimpleViTClassifier:
    """根据层组划分将深层模型压缩成浅层中间模型 A'。

    当前默认支持参数级压缩，保留扩展位用于特征对齐版本。
    """
    if mode != "param_average":
        raise NotImplementedError("当前版本仅实现 param_average 模式。")

    intermediate_model = deepcopy(deep_model)
    new_layers = nn.ModuleList()

    source_layers = list(deep_model.encoder_layers)
    for group in groups:
        compressed = compress_group_by_param_average(
            layers=source_layers,
            group=group,
            layer_importance=layer_importance,
        )
        new_layers.append(compressed)

    intermediate_model.encoder_layers = new_layers
    intermediate_model.config.depth = len(groups)
    return intermediate_model


@torch.no_grad()
def collect_group_io_samples(
    deep_model: SimpleViTClassifier,
    images: torch.Tensor,
    group: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """采样层组输入输出特征，用于后续特征对齐。"""
    deep_model.eval()
    x = deep_model.forward_tokens(images)

    start, end = group
    for idx in range(start):
        x = deep_model.encoder_layers[idx](x)
    group_input = x.clone()

    for idx in range(start, end + 1):
        x = deep_model.encoder_layers[idx](x)
    group_output = x
    return group_input, group_output
