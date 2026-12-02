"""Live mode qua Claude Code CLI (`claude -p`): dùng đăng nhập sẵn của CLI, không cần API key.

Bật bằng biến môi trường LAB_USE_CLAUDE_CLI=1 (tuỳ chọn CLAUDE_CLI_MODEL, mặc định "haiku").
CLI không giữ trạng thái giữa các lệnh nên agent tự đưa lịch sử/hồ sơ vào prompt mỗi lượt.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile


def cli_enabled(force_offline: bool) -> bool:
    return (
        not force_offline
        and os.getenv("LAB_USE_CLAUDE_CLI", "").strip().lower() in {"1", "true", "yes", "on"}
        and shutil.which("claude") is not None
    )


def complete(prompt: str, system: str, timeout: int = 120) -> str:
    """Gọi CLI một lần, trả về văn bản. Ném lỗi (SubprocessError/OSError/ValueError/KeyError) nếu thất bại."""
    cmd = [
        "claude", "-p", "--output-format", "json",
        "--tools", "", "--no-session-persistence", "--setting-sources", "",
        "--model", os.getenv("CLAUDE_CLI_MODEL", "haiku"),
        "--system-prompt", system,
    ]
    # Bỏ các biến API khỏi môi trường của CLI: .env của lab có thể chứa ANTHROPIC_API_KEY, và nếu có biến này
    # `claude` sẽ tính tiền vào key đó (hết credit thì lỗi) thay vì dùng đăng nhập sẵn của CLI.
    env = {k: v for k, v in os.environ.items() if k not in {"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL"}}
    proc = subprocess.run(
        cmd, input=prompt, capture_output=True, text=True, timeout=timeout, env=env,
        cwd=tempfile.gettempdir(), check=True,  # cwd trung lập: không nạp CLAUDE.md của project
    )
    text = str(json.loads(proc.stdout)["result"]).strip()
    if not text:
        raise ValueError("CLI trả về rỗng")
    return text
