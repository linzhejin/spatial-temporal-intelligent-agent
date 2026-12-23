"""Report example counts in the current parser and explanation prompt files."""

from __future__ import annotations

import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROMPTS_DIR = PROJECT_ROOT / "agents" / "prompts"


def count_parser_examples(text: str) -> int:
    return len(re.findall(r'输入："[^"]*"\s*\n输出：\{', text))


def count_explanation_examples(text: str) -> int:
    return len(re.findall(r"示例(?:\s*\d+)?\s*[：:]", text))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser_text = (PROMPTS_DIR / "parse_system.txt").read_text(encoding="utf-8")
    explanation_text = (PROMPTS_DIR / "explain_system.txt").read_text(encoding="utf-8")
    print("提示词示例数量统计，不作为验收判定")
    print(f"解析提示词示例：{count_parser_examples(parser_text)}")
    print(f"解释提示词示例：{count_explanation_examples(explanation_text)}")


if __name__ == "__main__":
    main()
