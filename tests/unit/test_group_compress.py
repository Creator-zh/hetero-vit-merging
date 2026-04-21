"""层组参数压缩单元测试。"""

import torch
from torch import nn

from src.merge.group_compress import compress_group_by_param_average


def test_param_average_keeps_parameter_shape() -> None:
    """验证压缩后层参数维度与原层一致。"""
    layers = [nn.Linear(4, 4, bias=True) for _ in range(3)]
    for idx, layer in enumerate(layers):
        nn.init.constant_(layer.weight, float(idx + 1))
        nn.init.constant_(layer.bias, float(idx + 1))

    compressed = compress_group_by_param_average(
        layers=layers,
        group=(0, 2),
        layer_importance=[1.0, 2.0, 3.0],
    )

    assert compressed.weight.shape == layers[0].weight.shape
    assert compressed.bias.shape == layers[0].bias.shape
    assert torch.isfinite(compressed.weight).all()
