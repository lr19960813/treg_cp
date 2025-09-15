# tests/conftest.py
# 让 pytest 在运行时把 ./src 加进 sys.path（兼容带空格/日文路径）
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # 项目根目录
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
