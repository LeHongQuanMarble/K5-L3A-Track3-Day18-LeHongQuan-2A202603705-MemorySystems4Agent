from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    """NFC + casefold: gõ tổ hợp (NFD) hay viết hoa đều so khớp được."""
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _coverage(answer: str, expected: list[str]) -> float:
    if not expected:
        return 0.0
    text = _norm(answer)
    return sum(_norm(e) in text for e in expected) / len(expected)


def recall_points(answer: str, expected: list[str]) -> float:
    """1 = đủ mọi chuỗi kỳ vọng, 0.5 = có một phần, 0 = không có (expected rỗng cũng là 0)."""
    cov = _coverage(answer, expected)
    return 1.0 if cov == 1.0 else 0.5 if cov > 0 else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Heuristic 0-5: 5 x tỉ lệ chuỗi kỳ vọng có mặt, trừ 1 nếu trả lời dài hơn 400 ký tự.
    Giới hạn: chỉ so khớp chuỗi, không hiểu ngữ nghĩa (không bắt được fact cũ sai nằm cạnh fact đúng)."""
    if not (answer or "").strip():
        return 0.0
    score = 5.0 * _coverage(answer, expected)
    if len(answer) > 400:
        score -= 1.0
    return max(0.0, min(5.0, score))


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    users = {c["user_id"] for c in conversations}
    size_before = sum(agent.memory_file_size(u) for u in users)
    threads: list[str] = []
    recalls: list[float] = []
    qualities: list[float] = []

    for conv in conversations:
        uid = conv["user_id"]
        train = f"{conv['id']}-train"
        threads.append(train)
        for turn in conv["turns"]:
            agent.reply(uid, train, turn)
        for i, q in enumerate(conv["recall_questions"]):
            fresh = f"{conv['id']}-recall-{i}"          # mỗi câu recall một thread mới
            threads.append(fresh)
            answer = agent.reply(uid, fresh, q["question"])["response"]   # chỉ đưa câu hỏi cho agent
            recalls.append(recall_points(answer, q["expected_contains"]))  # đáp án chỉ dùng để chấm
            qualities.append(heuristic_quality(answer, q["expected_contains"]))

    size_after = sum(agent.memory_file_size(u) for u in users)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=sum(recalls) / len(recalls) if recalls else 0.0,
        response_quality=sum(qualities) / len(qualities) if qualities else 0.0,
        memory_growth_bytes=size_after - size_before,
        compactions=sum(agent.compaction_count(t) for t in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    lines = [
        "| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall "
        "| Response quality | Memory growth (bytes) | Compactions |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.agent_name} | {r.agent_tokens_only} | {r.prompt_tokens_processed} "
            f"| {r.recall_score:.2f} | {r.response_quality:.2f} | {r.memory_growth_bytes} | {r.compactions} |"
        )
    return "\n".join(lines)


def _run_suite(title: str, path: Path, config) -> str:
    conversations = load_conversations(path)
    turns = sum(len(c["turns"]) for c in conversations)
    questions = sum(len(c["recall_questions"]) for c in conversations)
    rows = []
    for name, cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        with tempfile.TemporaryDirectory() as tmp:     # state sạch cho từng agent, tự dọn khi xong
            suite_config = replace(config, state_dir=Path(tmp))
            agent = cls(suite_config, force_offline=True)
            rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
    header = f"## {title}: {len(conversations)} conversation, {turns} lượt, {questions} câu recall"
    return header + "\n\n" + format_rows(rows)


def main() -> None:
    config = load_config(Path(__file__).resolve().parents[2])
    data = config.data_dir
    print(_run_suite("Standard", data / "conversations.json", config))
    print()
    print(_run_suite("Stress", data / "advanced_long_context.json", config))


if __name__ == "__main__":
    main()
