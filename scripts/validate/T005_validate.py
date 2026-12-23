"""Check the current parser and explanation prompt contracts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from agents import explainer, parser  # noqa: E402
from agents.parser import FEW_SHOT_EXAMPLES, TaskIntent  # noqa: E402


def validate_parser_prompt() -> tuple[dict[str, bool], list[str]]:
    prompt = parser._load_system_prompt()
    checks = {
        "任务类型和策略字段": all(
            item in prompt for item in ('"path_planning"', '"poi_query"', 'strategy_hint')
        ),
        "地点解析由后端匹配": (
            "后端会把提取到的名字与校内地点数据库匹配" in prompt
            and "{poi_list_json}" not in prompt
        ),
        "策略提示不直接生成固定权重": (
            "不生成固定策略的数值权重" in prompt
            and '"weights": null' in prompt
        ),
        "Few-shot 覆盖多种任务": len({json.loads(output)["task_type"]
                                      for _, output in FEW_SHOT_EXAMPLES}) >= 3,
        "Few-shot 均符合 TaskIntent": True,
    }
    errors = []
    for index, (_, output) in enumerate(FEW_SHOT_EXAMPLES, 1):
        try:
            TaskIntent.model_validate(json.loads(output))
        except Exception as error:
            checks["Few-shot 均符合 TaskIntent"] = False
            errors.append(f"第 {index} 条 Few-shot 无法通过 TaskIntent 校验：{error}")
    return checks, errors


def validate_prompt_loading() -> dict[str, bool]:
    parser_source = (parser.PROMPTS_DIR / "parse_system.txt").read_text(encoding="utf-8")
    explainer_source = (explainer.PROMPTS_DIR / "explain_system.txt").read_text(encoding="utf-8")
    parser_prompt = parser._load_system_prompt()
    explainer_prompt = explainer._load_system_prompt()
    return {
        "解析提示词按文件加载": parser_prompt == parser_source and len(parser_prompt) > 200,
        "解释提示词按文件加载": explainer_prompt == explainer_source and len(explainer_prompt) > 100,
    }


def main() -> int:
    checks, errors = validate_parser_prompt()
    checks.update(validate_prompt_loading())
    print("T-005 当前提示词契约检查")
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}  {name}")
    for error in errors:
        print(f"FAIL  {error}")
    passed_count = sum(checks.values())
    print(f"结果：{passed_count}/{len(checks)} 项通过")
    return 0 if passed_count == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
