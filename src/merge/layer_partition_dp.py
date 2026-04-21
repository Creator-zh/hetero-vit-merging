"""基于动态规划的层组划分。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PartitionResult:
    """层组划分结果。"""

    groups: list[tuple[int, int]]
    dp_table: np.ndarray
    prev_table: np.ndarray


def _segment_cost_variance(scores: np.ndarray, start: int, end: int) -> float:
    """方差型代价：衡量区间内层重要性分数的离散程度。"""
    segment = scores[start : end + 1]
    return float(np.mean((segment - segment.mean()) ** 2))


def _segment_cost_diff(scores: np.ndarray, start: int, end: int) -> float:
    """差分型代价：衡量相邻层变化不一致程度。"""
    if end <= start:
        return 0.0
    segment = scores[start : end + 1]
    diff = np.abs(np.diff(segment))
    return float(np.sum(diff))


def partition_layers_dp(
    layer_importance: list[float],
    target_groups: int,
    cost_mode: str = "variance",
) -> PartitionResult:
    """将 L_A 层划分为 target_groups 个连续层组。

    参数:
        layer_importance: 每一层的重要性分数 s_l。
        target_groups: 目标层组数量，通常等于浅层模型 B 的深度 L_B。
        cost_mode: 区间代价类型，支持 variance 或 diff。
    """
    scores = np.asarray(layer_importance, dtype=np.float64)
    num_layers = len(scores)

    if target_groups <= 0 or target_groups > num_layers:
        raise ValueError("target_groups 必须在 [1, num_layers] 范围内。")

    cost_fn = _segment_cost_variance if cost_mode == "variance" else _segment_cost_diff
    dp = np.full((target_groups + 1, num_layers + 1), np.inf, dtype=np.float64)
    prev = np.full((target_groups + 1, num_layers + 1), -1, dtype=np.int64)

    dp[0, 0] = 0.0

    for m in range(1, target_groups + 1):
        for l in range(1, num_layers + 1):
            for k in range(m - 1, l):
                segment_cost = cost_fn(scores, k, l - 1)
                candidate = dp[m - 1, k] + segment_cost
                if candidate < dp[m, l]:
                    dp[m, l] = candidate
                    prev[m, l] = k

    groups: list[tuple[int, int]] = []
    l = num_layers
    for m in range(target_groups, 0, -1):
        k = int(prev[m, l])
        if k < 0:
            raise RuntimeError("动态规划回溯失败，请检查输入参数。")
        groups.append((k, l - 1))
        l = k

    groups.reverse()
    return PartitionResult(groups=groups, dp_table=dp, prev_table=prev)
