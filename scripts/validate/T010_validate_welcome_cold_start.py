"""Validate the current welcome overlay structure and behavior tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def static_checks() -> dict[str, bool]:
    html = (PROJECT_ROOT / "static" / "index.html").read_text(encoding="utf-8")
    css = (PROJECT_ROOT / "static" / "css" / "style.css").read_text(encoding="utf-8")
    script = (PROJECT_ROOT / "static" / "js" / "welcome-cold-start.js").read_text(encoding="utf-8")
    return {
        "欢迎层默认隐藏并标记无障碍状态": (
            'id="welcome-overlay"' in html
            and 'class="welcome-overlay hidden"' in html
            and 'aria-hidden="true"' in html
        ),
        "欢迎层包含快捷入口和关闭操作": (
            'class="welcome-shortcuts"' in html
            and 'data-close-welcome="true"' in html
            and 'id="welcome_dont_show"' in html
        ),
        "页面加载独立欢迎交互模块": (
            "/js/welcome-cold-start.js" in html
            and "window.WelcomeColdStart" in script
        ),
        "欢迎层有桌面与窄屏样式": (
            ".welcome-overlay" in css
            and ".welcome-card" in css
            and "@media" in css
        ),
        "样式支持减少动态效果偏好": "prefers-reduced-motion" in css,
    }


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    checks = static_checks()
    print("T-010 当前欢迎页检查")
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}  {name}")

    node = subprocess.run(
        ["node", "--test", "tests/js/welcome-cold-start.test.js"],
        cwd=PROJECT_ROOT,
        check=False,
    )
    passed = all(checks.values()) and node.returncode == 0
    print(f"结果：{'通过' if passed else '未通过'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
