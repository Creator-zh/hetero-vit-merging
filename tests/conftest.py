"""测试公共配置。

将仓库根目录加入 Python 路径，确保 `import src.*` 在测试环境下可用。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
