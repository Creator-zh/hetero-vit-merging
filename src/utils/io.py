"""实验目录与元信息落盘工具。"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


def create_experiment_dir(root: str | Path, experiment_name: str) -> Path:
    """创建实验目录，格式为 timestamp_experiment_name。"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_dir = Path(root) / f"{timestamp}_{experiment_name}"
    experiment_dir.mkdir(parents=True, exist_ok=True)
    return experiment_dir


def dump_yaml(data: dict[str, Any], path: str | Path) -> None:
    """将配置字典保存为 YAML 文件。"""
    file_path = Path(path)
    with file_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(data, file, sort_keys=False, allow_unicode=True)


def dump_json(data: dict[str, Any], path: str | Path) -> None:
    """将实验元信息保存为 JSON 文件。"""
    file_path = Path(path)
    with file_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def get_git_hash() -> str:
    """读取当前 Git 提交哈希；若失败返回 unknown。"""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def capture_pip_freeze(path: str | Path) -> None:
    """记录当前 Python 依赖版本快照。"""
    file_path = Path(path)
    try:
        result = subprocess.run(
            ["pip", "freeze"],
            check=True,
            capture_output=True,
            text=True,
        )
        file_path.write_text(result.stdout, encoding="utf-8")
    except Exception:
        file_path.write_text("pip freeze unavailable\n", encoding="utf-8")
