"""OT 融合实现：层间最优运输 + 参数级融合。

核心步骤：
1. 为 A' 与 B 的每个 Encoder 层构建统计签名；
2. 用签名距离构建代价矩阵，并通过 Sinkhorn 迭代求运输计划；
3. 按运输计划将 B 的层参数加权映射到 A' 的层空间；
4. 使用线性投影对齐任意维度不一致的参数形状（含 d_A != d_B 场景）；
5. 得到可继续训练的融合模型。
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import Tensor

from src.models.simple_vit import SimpleViTClassifier


@dataclass
class OTFusionMeta:
    """OT 融合元信息。"""

    cost_matrix: Tensor
    transport_plan: Tensor


def _layer_signature(layer: torch.nn.Module) -> Tensor:
    """提取层签名向量，用于构建层间 OT 代价。"""
    stats: list[Tensor] = []
    for param in layer.parameters():
        param_fp = param.detach().float()
        abs_param = param_fp.abs()
        stats.append(
            torch.stack(
                [
                    param_fp.mean(),
                    param_fp.std(unbiased=False),
                    abs_param.mean(),
                    abs_param.max(),
                    param_fp.norm() / torch.sqrt(torch.tensor(float(param_fp.numel()), device=param_fp.device)),
                    torch.log1p(torch.tensor(float(param_fp.numel()), device=param_fp.device)),
                ]
            )
        )
    if not stats:
        return torch.zeros(6)
    return torch.stack(stats, dim=0).mean(dim=0)


def _pairwise_l2_cost(signatures_a: list[Tensor], signatures_b: list[Tensor]) -> Tensor:
    """构建层间代价矩阵 C[i, j] = ||sig_a_i - sig_b_j||^2。"""
    matrix = torch.zeros((len(signatures_a), len(signatures_b)), dtype=torch.float32)
    for i, sig_a in enumerate(signatures_a):
        for j, sig_b in enumerate(signatures_b):
            matrix[i, j] = torch.sum((sig_a - sig_b) ** 2)
    return matrix


def _sinkhorn_transport(
    cost_matrix: Tensor,
    epsilon: float = 0.05,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> Tensor:
    """计算带熵正则的最优运输计划。"""
    num_a, num_b = cost_matrix.shape
    a = torch.full((num_a,), 1.0 / num_a, dtype=cost_matrix.dtype, device=cost_matrix.device)
    b = torch.full((num_b,), 1.0 / num_b, dtype=cost_matrix.dtype, device=cost_matrix.device)

    kernel = torch.exp(-cost_matrix / max(epsilon, 1e-8))
    kernel = torch.clamp(kernel, min=1e-12)
    u = torch.ones_like(a)
    v = torch.ones_like(b)

    for _ in range(max_iter):
        prev_u = u.clone()
        kv = kernel @ v
        u = a / torch.clamp(kv, min=1e-12)
        ktu = kernel.t() @ u
        v = b / torch.clamp(ktu, min=1e-12)
        if torch.max(torch.abs(u - prev_u)) < tol:
            break

    transport = torch.diag(u) @ kernel @ torch.diag(v)
    transport = transport / torch.clamp(transport.sum(), min=1e-12)
    return transport


def _linear_projection_matrix(source_dim: int, target_dim: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    """构建 1D 线性插值投影矩阵，将 source_dim 对齐到 target_dim。"""
    if source_dim == target_dim:
        return torch.eye(target_dim, device=device, dtype=dtype)
    if source_dim == 1:
        return torch.ones((target_dim, 1), device=device, dtype=dtype)

    projection = torch.zeros((target_dim, source_dim), device=device, dtype=dtype)
    source_positions = torch.linspace(0, source_dim - 1, steps=target_dim, device=device, dtype=dtype)

    left_idx = torch.floor(source_positions).long()
    right_idx = torch.clamp(left_idx + 1, max=source_dim - 1)
    right_weight = source_positions - left_idx.to(dtype)
    left_weight = 1.0 - right_weight

    projection[torch.arange(target_dim), left_idx] += left_weight
    projection[torch.arange(target_dim), right_idx] += right_weight
    return projection


def _project_tensor_to_shape(tensor: Tensor, target_shape: torch.Size) -> Tensor:
    """通过逐轴线性投影将任意张量对齐到目标形状。"""
    projected = tensor.detach().float()
    for axis, target_dim in enumerate(target_shape):
        source_dim = projected.shape[axis]
        if source_dim == target_dim:
            continue
        proj_matrix = _linear_projection_matrix(
            source_dim=source_dim,
            target_dim=target_dim,
            device=projected.device,
            dtype=projected.dtype,
        )
        moved = torch.movedim(projected, axis, 0)
        flattened = moved.reshape(source_dim, -1)
        aligned = proj_matrix @ flattened
        moved_back = aligned.reshape((target_dim,) + moved.shape[1:])
        projected = torch.movedim(moved_back, 0, axis)
    return projected


def _transport_weighted_layer_state(
    layer_key: str,
    layer_idx: int,
    state_a: dict[str, Tensor],
    state_b: dict[str, Tensor],
    transport_row: Tensor,
    depth_b: int,
) -> dict[str, Tensor]:
    """将 B 的多个层参数按运输权重聚合到 A 的某一层。"""
    fused: dict[str, Tensor] = {}

    row_sum = torch.clamp(transport_row.sum(), min=1e-12)
    normalized_row = transport_row / row_sum

    for key, tensor_a in state_a.items():
        if not key.startswith(layer_key):
            continue

        # 把 A 的层内参数键映射到 B 的对应层参数键。
        suffix = key.split(f"encoder_layers.{layer_idx}.", maxsplit=1)[1]
        candidates: list[Tensor] = []
        for j in range(depth_b):
            key_b = f"encoder_layers.{j}.{suffix}"
            tensor_b = state_b[key_b]
            candidates.append(_project_tensor_to_shape(tensor_b, tensor_a.shape))

        stacked = torch.stack(candidates, dim=0)  # [depth_b, ...]
        view_shape = (depth_b,) + (1,) * (stacked.ndim - 1)
        weighted = (stacked * normalized_row.view(*view_shape)).sum(dim=0)
        fused[key] = weighted.to(dtype=tensor_a.dtype, device=tensor_a.device)

    return fused


def _fuse_non_encoder_parameters(
    state_a: dict[str, Tensor],
    state_b: dict[str, Tensor],
    alpha: float,
) -> dict[str, Tensor]:
    """融合非 encoder 层参数（patch embed / cls token / pos embed / norm / head）。"""
    merged: dict[str, Tensor] = {}
    for key, tensor_a in state_a.items():
        if key.startswith("encoder_layers."):
            continue
        tensor_b = state_b[key]
        aligned_b = _project_tensor_to_shape(tensor_b, tensor_a.shape)
        merged[key] = (alpha * tensor_a + (1.0 - alpha) * aligned_b).to(
            dtype=tensor_a.dtype,
            device=tensor_a.device,
        )
    return merged


def ot_fusion_entry(
    model_a_prime: SimpleViTClassifier,
    model_b: SimpleViTClassifier,
    alpha: float = 0.5,
    epsilon: float = 0.05,
    sinkhorn_iters: int = 200,
    sinkhorn_tol: float = 1e-6,
    return_meta: bool = False,
) -> SimpleViTClassifier | tuple[SimpleViTClassifier, OTFusionMeta]:
    """融合 A' 与 B，返回可训练的融合模型。

    参数说明：
    - alpha: A' 与运输后 B 参数的融合权重；
    - epsilon/sinkhorn_iters/sinkhorn_tol: Sinkhorn 求解超参数；
    - return_meta: 是否返回 OT 代价矩阵与运输计划。
    """

    fused_model = deepcopy(model_a_prime)
    depth_a = len(model_a_prime.encoder_layers)
    depth_b = len(model_b.encoder_layers)

    state_a = model_a_prime.state_dict()
    state_b = model_b.state_dict()
    merged_state = state_a.copy()

    signatures_a = [_layer_signature(layer).cpu() for layer in model_a_prime.encoder_layers]
    signatures_b = [_layer_signature(layer).cpu() for layer in model_b.encoder_layers]
    cost_matrix = _pairwise_l2_cost(signatures_a, signatures_b)
    transport = _sinkhorn_transport(
        cost_matrix=cost_matrix,
        epsilon=epsilon,
        max_iter=sinkhorn_iters,
        tol=sinkhorn_tol,
    )

    # encoder 参数：先按运输计划聚合 B，再与 A 做凸组合。
    for i in range(depth_a):
        layer_prefix = f"encoder_layers.{i}."
        transported = _transport_weighted_layer_state(
            layer_key=layer_prefix,
            layer_idx=i,
            state_a=state_a,
            state_b=state_b,
            transport_row=transport[i],
            depth_b=depth_b,
        )
        for key, transported_tensor in transported.items():
            merged_state[key] = (
                alpha * state_a[key] + (1.0 - alpha) * transported_tensor
            ).to(dtype=state_a[key].dtype, device=state_a[key].device)

    # 非 encoder 参数：按对应键融合，自动做形状投影。
    merged_state.update(
        _fuse_non_encoder_parameters(
            state_a=state_a,
            state_b=state_b,
            alpha=alpha,
        )
    )

    fused_model.load_state_dict(merged_state)
    if return_meta:
        return fused_model, OTFusionMeta(cost_matrix=cost_matrix, transport_plan=transport)
    return fused_model
