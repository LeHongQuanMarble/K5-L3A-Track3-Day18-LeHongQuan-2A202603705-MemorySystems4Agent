from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from typing import Any

import claude_cli
from config import LabConfig, load_config
from live_model import get_live_chat_model
from memory_store import estimate_tokens, extract_profile_updates
from model_provider import build_chat_model, message_text, turn_messages

_QUESTION_FIELDS = [
    (("tên",), "name", "tên"),
    (("ở đâu", "sống", "nơi ở"), "location", "nơi ở"),
    (("nghề", "làm gì", "công việc"), "profession", "nghề nghiệp"),
    (("style", "kiểu trả lời", "trả lời như"), "response_style", "style trả lời"),
    (("uống",), "favorite_drink", "đồ uống yêu thích"),
    (("món ăn", "ăn"), "favorite_food", "món ăn yêu thích"),
    (("nuôi", "thú cưng"), "pet", "thú cưng"),
]

@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """TODO CP2: implement Agent A.

    Requirements:
    - Within-session memory only
    - No persistent `User.md`
    - Should forget long-term facts across new threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False, llm: Any = None) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None
        # Bonus B3: agent LangChain (create_agent + InMemorySaver); llm có thể được tiêm vào để test không cần mạng.
        self.llm = llm if llm is not None else get_live_chat_model(self.config, force_offline)
        if self.llm is not None and not force_offline:
            try:
                self.langchain_agent = self._maybe_build_langchain_agent()
            except Exception:  # thiếu langchain/langgraph -> dùng đường CLI trực tiếp hoặc offline
                self.langchain_agent = None
        # Live qua Claude CLI (dùng đăng nhập sẵn của `claude`, không cần API key).
        # Bật bằng: LAB_USE_CLAUDE_CLI=1 (tuỳ chọn CLAUDE_CLI_MODEL, mặc định "haiku").
        self.use_claude_cli = claude_cli.cli_enabled(force_offline)

    def _session(self, thread_id: str) -> SessionState:
        return self.sessions.setdefault(thread_id, SessionState())

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP2: return the agent response and token accounting.

        Pseudocode:
        - If a live agent exists, call the live path.
        - Otherwise use a deterministic offline path.

        Return contract (dùng chung cho benchmark và chấm tự động):
        - trả về `dict` có ít nhất key `"response"` (str): câu trả lời của agent
        - có thể thêm key khác, ví dụ `"prompt_tokens"`, `"mode"`
        """

        if self.langchain_agent is not None:
            try:
                return self._reply_langchain(thread_id, message)
            except Exception:
                pass  # lỗi mạng/credit/CLI -> quay về offline để benchmark không chết
        if self.use_claude_cli:
            try:
                return self._reply_claude_cli(thread_id, message)
            except (subprocess.SubprocessError, OSError, ValueError, KeyError):
                pass  # CLI lỗi/hết thời gian -> quay về offline để benchmark không chết
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        # TODO CP2: return cumulative agent token count for one thread.
        s = self.sessions.get(thread_id)
        return s.token_usage if s else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        # TODO CP2: estimate how much prompt context this baseline kept processing.
        s = self.sessions.get(thread_id)
        return s.prompt_tokens_processed if s else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP2: implement a simple offline behavior.

        Suggested behavior:
        - Store the new user message in the session
        - Generate a short deterministic reply
        - Update token counts
        - Never remember facts across different thread ids
        """
        session = self._session(thread_id)
        # 1. Prompt = toàn bộ lịch sử cũ + tin hiện tại (đúng một lần)
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages) + estimate_tokens(message)
        # 2. Chỉ dùng lịch sử CỦA THREAD NÀY để trả lời
        known: dict[str, str] = {}
        for m in session.messages:
            if m["role"] == "user":
                known.update(extract_profile_updates(m["content"]))
        known.update(extract_profile_updates(message))
        text = self._answer(message, known)
        # 3. Lưu cả hai tin, cộng bộ đếm
        session.messages.append({"role": "user", "content": message})
        session.messages.append({"role": "assistant", "content": text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(text)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": text, "prompt_tokens": prompt_tokens, "mode": "offline"}
    @staticmethod
    def _answer(message: str, known: dict[str, str]) -> str:
        low = message.casefold()
        if "?" not in message and not low.startswith(("bạn có thể", "nhắc lại")):
            return "Mình đã ghi nhận trong cuộc trò chuyện này."
        parts, missing = [], []
        for keys, field_name, label in _QUESTION_FIELDS:
            if any(k in low for k in keys):
                if field_name in known:
                    parts.append(f"{label}: {known[field_name]}")
                else:
                    missing.append(label)
        if parts and not missing:
            return "Theo cuộc trò chuyện này, " + "; ".join(parts) + "."
        if parts:
            return "Theo cuộc trò chuyện này, " + "; ".join(parts) + f". Mình chưa biết {', '.join(missing)}."
        return "Mình chưa có thông tin đó trong cuộc trò chuyện này."

    def _reply_claude_cli(self, thread_id: str, message: str) -> dict[str, Any]:
        """Gọi `claude -p`. CLI không giữ trạng thái giữa các lệnh (--no-session-persistence),
        nên lịch sử CỦA THREAD NÀY do mình giữ trong SessionState rồi đưa vào prompt mỗi lượt."""
        session = self._session(thread_id)
        history = "\n".join(
            f"{'Người dùng' if m['role'] == 'user' else 'Trợ lý'}: {m['content']}" for m in session.messages
        )
        prompt = (
            (f"Lịch sử cuộc trò chuyện:\n{history}\n\n" if history else "")
            + f"Người dùng: {message}\n\nHãy trả lời tin nhắn cuối của người dùng."
        )
        text = claude_cli.complete(
            prompt,
            "Bạn là trợ lý. Chỉ dựa vào cuộc trò chuyện được đưa ra, không đoán thông tin "
            "người dùng chưa nói. Trả lời ngắn gọn bằng tiếng Việt.",
        )

        # Dùng cùng cách ước lượng như offline để hai chế độ so sánh được.
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages) + estimate_tokens(message)
        session.messages.append({"role": "user", "content": message})
        session.messages.append({"role": "assistant", "content": text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(text)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": text, "prompt_tokens": prompt_tokens, "mode": "claude-cli"}

    def _maybe_build_langchain_agent(self):
        """Agent LangChain chỉ nhớ theo thread (InMemorySaver), không có User.md — đúng vai trò đối chứng."""
        from langchain.agents import create_agent
        from langgraph.checkpoint.memory import InMemorySaver

        return create_agent(
            self.llm,
            tools=[],
            system_prompt="Bạn là trợ lý. Chỉ dựa vào cuộc trò chuyện được đưa ra, không đoán thông tin "
            "người dùng chưa nói. Trả lời ngắn gọn bằng tiếng Việt.",
            checkpointer=InMemorySaver(),
        )

    def _reply_langchain(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self._session(thread_id)
        result = self.langchain_agent.invoke(
            {"messages": [{"role": "user", "content": message}]},
            config={"configurable": {"thread_id": thread_id}},  # InMemorySaver nhớ theo thread_id
        )
        text = message_text(result["messages"][-1]).strip()
        if not text:
            raise ValueError("model trả về rỗng")
        # Cùng cách ước lượng như offline để hai chế độ so sánh được.
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages) + estimate_tokens(message)
        session.messages.append({"role": "user", "content": message})
        session.messages.append({"role": "assistant", "content": text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(text)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": text, "prompt_tokens": prompt_tokens, "mode": "langchain"}
