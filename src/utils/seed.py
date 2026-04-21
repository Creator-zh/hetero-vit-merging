"""随机种子设置工具。"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_global_seed(seed: int) -> None:
    """统一设置 Python / NumPy / PyTorch 随机种子。

    说明：
    - 深度学习实验在不固定随机种子的情况下，结果波动会较大；
    - 这里同时设置 cudnn 选项，优先保证可复现。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
