"""Bonus B3: so sánh offline với live (Claude CLI) trên bộ Stress.

Chạy:  LAB_USE_CLAUDE_CLI=1 python lab/src/live_compare.py
Không cần API key (dùng đăng nhập sẵn của `claude`). Log không chứa secret.
"""

from __future__ import annotations

import collections
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import claude_cli
from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from benchmark import format_rows, load_conversations, run_agent_benchmark
from config import load_config


class ModeCounter:
    """Bọc agent để đếm lượt chạy theo mode, tránh nhầm lượt fallback offline là live."""

    def __init__(self, agent):
        self._agent, self.modes = agent, collections.Counter()

    def reply(self, user_id, thread_id, message):
        result = self._agent.reply(user_id, thread_id, message)
        self.modes[result.get("mode", "?")] += 1
        return result

    def __getattr__(self, name):
        return getattr(self._agent, name)


def run(config, conversations, live: bool):
    rows, modes = [], {}
    for name, cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = replace(config, state_dir=Path(tmp))
            agent = ModeCounter(cls(cfg, force_offline=not live))
            rows.append(run_agent_benchmark(name, agent, conversations, cfg))
            modes[name] = dict(agent.modes)
    return rows, modes


def main() -> None:
    if not claude_cli.cli_enabled(force_offline=False):
        raise SystemExit("Đặt LAB_USE_CLAUDE_CLI=1 và cài `claude` CLI để chạy live.")
    config = load_config(Path(__file__).resolve().parents[2])
    conversations = load_conversations(config.data_dir / "advanced_long_context.json")
    print("## Stress — offline (xác định)\n")
    rows, modes = run(config, conversations, live=False)
    print(format_rows(rows), "\nmodes:", modes, "\n")
    start = time.time()
    print("## Stress — live (Claude CLI)\n")
    rows, modes = run(config, conversations, live=True)
    print(format_rows(rows), "\nmodes:", modes)
    print(f"\nThời gian live: {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
