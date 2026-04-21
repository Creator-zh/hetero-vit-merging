"""配置管理工具。

该模块实现基于 YAML 的多文件合并配置：
1. 先读取基础配置；
2. 再按 data/model/merge/train/experiment 顺序覆盖；
3. 最后可用 CLI 覆盖少量关键字段。
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def _deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """递归更新字典，保证多级配置可以按层覆盖。"""
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_update(result[key], value)
        else:
            result[key] = value
    return result


def load_yaml(path: str | Path) -> dict[str, Any]:
    """读取单个 YAML 文件。"""
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    if not isinstance(data, dict):
        raise ValueError(f"配置文件必须是字典结构: {file_path}")
    return data


def build_config(config_paths: list[str | Path]) -> dict[str, Any]:
    """将多个配置文件按顺序合并。"""
    merged: dict[str, Any] = {}
    for path in config_paths:
        merged = _deep_update(merged, load_yaml(path))
    return merged
