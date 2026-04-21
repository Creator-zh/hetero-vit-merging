"""层组压缩实现：参数加权平均与特征对齐。"""

from __future__ import annotations

from copy import deepcopy

import torch
from torch import Tensor, nn


def _normalize_weights(scores: list[float]) -> Tensor:
    """将层重要性分数归一化为权重。"""
    score_tensor = torch.tensor(scores, dtype=torch.float32)
    if torch.all(score_tensor <= 0):
        score_tensor = torch.ones_like(score_tensor)
    normalized = score_tensor / score_tensor.sum()
    return normalized


def compress_group_by_param_average(
    layers: list[nn.Module],
    group: tuple[int, int],
    layer_importance: list[float],
) -> nn.Module:
    """按层重要性加权平均层组参数，得到单层近似。"""
    start, end = group
    selected_layers = layers[start : end + 1]
    selected_scores = layer_importance[start : end + 1]
    weights = _normalize_weights(selected_scores)

    compressed_layer = deepcopy(selected_layers[len(selected_layers) // 2])
    state_dicts = [layer.state_dict() for layer in selected_layers]
    merged_state = {}

    for key in state_dicts[0].keys():
        stacked = torch.stack([state[key] for state in state_dicts], dim=0)
        merged_state[key] = (stacked * weights.view(-1, *([1] * (stacked.ndim - 1)))).sum(dim=0)

    compressed_layer.load_state_dict(merged_state)
    return compressed_layer


def compress_group_by_feature_alignment(
    init_layer: nn.Module,
    group_input: Tensor,
    group_target_output: Tensor,
    steps: int = 50,
    lr: float = 1e-3,
    reg_lambda: float = 1e-4,
) -> nn.Module:
    """通过最小化 MSE + 参数正则进行浅层特征对齐。"""
    optimized_layer = deepcopy(init_layer)
    optimizer = torch.optim.Adam(optimized_layer.parameters(), lr=lr)

    init_params = {name: param.detach().clone() for name, param in optimized_layer.named_parameters()}

    for _ in range(steps):
        prediction = optimized_layer(group_input)
        mse_loss = torch.mean((prediction - group_target_output) ** 2)

        reg_loss = torch.tensor(0.0, device=group_input.device)
        for name, param in optimized_layer.named_parameters():
            reg_loss = reg_loss + torch.mean((param - init_params[name]) ** 2)

        total_loss = mse_loss + reg_lambda * reg_loss
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

    return optimized_layer
