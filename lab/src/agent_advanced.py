from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Callable

import claude_cli
from config import LabConfig, load_config
from live_model import get_live_chat_model
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_facts,
)
from model_provider import build_chat_model, message_text

_SEP = "\x1f"
_HEADER = "# Hồ sơ người dùng"
_STABLE_FIELDS = frozenset({"name", "favorite_drink", "favorite_food", "pet"})  # không decay
_TS = re.compile(r"\s*<!-- t=(\d+(?:\.\d+)?) -->\s*$")   # dấu thời gian của fact (chỉ khi bật decay)

# (từ khoá trong câu hỏi) -> field hồ sơ
_QUESTION_FIELDS = [
    (r"\btên\b", "name"),
    (r"ở đâu|\bở\b|\bsống\b|nơi ở", "location"),
    (r"nghề|làm gì|công việc", "profession"),
    (r"style|kiểu trả lời|trả lời như", "response_style"),
    (r"quan tâm", "interests"),
    (r"\buống\b", "favorite_drink"),
    (r"món ăn|\băn\b", "favorite_food"),
    (r"\bnuôi\b|thú cưng", "pet"),
]
_ASK_HINTS = ("nhắc lại", "hãy nhắc", "tóm tắt", "bạn biết", "bạn có thể", "mô tả")


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: hồ sơ User.md bền vững + compact memory + lịch sử gần nhất."""

    def __init__(
        self,
        config: LabConfig | None = None,
        force_offline: bool = False,
        decay_seconds: float | None = None,
        clock: Callable[[], float] = time.time,
        llm: Any = None,
        decay_exempt: frozenset[str] = _STABLE_FIELDS,
    ) -> None:
        """decay_seconds=None: không decay (mặc định, dùng cho benchmark). Nếu đặt, fact dễ đổi (nơi ở,
        nghề, style, mối quan tâm) không được nhắc lại trong decay_seconds giây sẽ hết hạn và bị xoá
        khỏi User.md; fact bền (decay_exempt: tên, đồ uống/món ăn yêu thích, thú cưng) không bao giờ
        hết hạn (bonus B2)."""
        self.config = config or load_config()
        self.force_offline = force_offline
        self.decay_seconds = decay_seconds
        self.clock = clock
        self.decay_exempt = frozenset(decay_exempt)
        self.use_claude_cli = claude_cli.cli_enabled(force_offline)
        # Bonus B3: chat model LangChain qua provider config (hoặc ChatClaudeCLI); tiêm llm để test không cần mạng.
        self.llm = llm if llm is not None else get_live_chat_model(self.config, force_offline)
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.langchain_agent = None

    # ---------- khoá thread: tách theo user ----------
    @staticmethod
    def _key(user_id: str, thread_id: str) -> str:
        return f"{user_id}{_SEP}{thread_id}"

    def _keys_for(self, thread_id: str) -> list[str]:
        suffix = _SEP + thread_id
        return [k for k in self.compact_memory.state if k.endswith(suffix)]

    # ---------- đọc / ghi hồ sơ ----------
    def _profile_entries(self, user_id: str) -> dict[str, tuple[str, float | None]]:
        """{field: (giá trị, dấu thời gian hoặc None)} đọc từ User.md."""
        entries: dict[str, tuple[str, float | None]] = {}
        for line in self.profile_store.read_text(user_id).splitlines():
            ts = None
            if m := _TS.search(line):
                ts, line = float(m.group(1)), line[: m.start()]
            for key, label in PROFILE_FIELDS.items():
                prefix = f"- {label}:"
                if line.startswith(prefix):
                    entries[key] = (line[len(prefix):].strip(), ts)
        return entries

    def _profile_facts(self, user_id: str) -> dict[str, str]:
        return {k: v for k, (v, _) in self._profile_entries(user_id).items()}

    def _prune_expired(self, user_id: str) -> None:
        """Bonus B2: xoá dòng fact quá hạn (chỉ khi bật decay)."""
        if self.decay_seconds is None:
            return
        text = self.profile_store.read_text(user_id)
        if not text:
            return
        now, kept = self.clock(), []
        for line in text.splitlines():
            m = _TS.search(line)
            if m and now - float(m.group(1)) > self.decay_seconds:
                continue
            kept.append(line)
        if len(kept) != len(text.splitlines()):
            self.profile_store.write_text(user_id, "\n".join(kept) + "\n")

    def _update_profile(self, user_id: str, updates: dict[str, tuple[str, float]]) -> None:
        # Bonus B1: chỉ ghi fact có confidence >= ngưỡng của config.
        updates = {k: v for k, (v, c) in updates.items() if c >= self.config.confidence_threshold}
        if not updates:
            return
        text = self.profile_store.read_text(user_id) or _HEADER + "\n"
        lines = text.splitlines()
        current = self._profile_facts(user_id)
        for key, value in updates.items():
            stamp = (
                f" <!-- t={self.clock():.0f} -->"
                if self.decay_seconds is not None and key not in self.decay_exempt
                else ""
            )
            if key == "response_style" and current.get("response_style"):
                have = [x.strip() for x in current["response_style"].split(",")]
                value = ", ".join(have + [x for x in (v.strip() for v in value.split(","))
                                          if x.casefold() not in [h.casefold() for h in have]])
            label = PROFILE_FIELDS.get(key, key)
            new_line = f"- {label}: {value}{stamp}"
            prefix = f"- {label}:"
            for i, line in enumerate(lines):
                if line.startswith(prefix):
                    lines[i] = new_line          # correction: thay giá trị cũ
                    break
            else:
                lines.append(new_line)
        self.profile_store.write_text(user_id, "\n".join(lines) + "\n")

    # ---------- API ----------
    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.llm is not None or self.use_claude_cli:
            try:
                mode = "langchain" if self.llm is not None else "claude-cli"
                return self._run_turn(user_id, thread_id, message, self._live_response, mode)
            except Exception:  # hết credit, lỗi mạng/CLI, model rỗng... -> quay về offline
                pass  # _run_turn đã hoàn tác tin user nên lượt này không bị đếm đôi
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(k) for k in self._keys_for(thread_id))

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        return self._run_turn(user_id, thread_id, message, self._offline_response, "offline")

    def _run_turn(self, user_id, thread_id, message, make_response, mode) -> dict[str, Any]:
        key = self._key(user_id, thread_id)
        self._prune_expired(user_id)                                      # (bonus) decay
        scored = extract_profile_facts(message)                           # 1. trích fact
        self._update_profile(user_id, scored)                             # 2. ghi User.md
        self.compact_memory.append(key, "user", message)                  # 3. thêm tin user
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)  # 4. đo prompt
        try:
            text = make_response(user_id, thread_id, message)             # 5. sinh response
        except Exception:
            self._rollback_user_turn(key)
            raise
        self.compact_memory.append(key, "assistant", text)                # 6. thêm tin assistant
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(text))
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        return {"response": text, "prompt_tokens": prompt_tokens, "mode": mode}

    def _rollback_user_turn(self, key: str) -> None:
        msgs = self.compact_memory.state.get(key, {}).get("messages")
        if msgs and msgs[-1]["role"] == "user":
            msgs.pop()

    def _live_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Bonus B3: response do Claude CLI sinh từ hồ sơ + summary + tin gần nhất."""
        ctx = self.compact_memory.context(self._key(user_id, thread_id))
        recent = "\n".join(
            f"{'Người dùng' if m['role'] == 'user' else 'Trợ lý'}: {m['content']}" for m in ctx["messages"]
        )
        prompt = (
            f"Hồ sơ người dùng (User.md):\n{self.profile_store.read_text(user_id) or '(trống)'}\n\n"
            f"Tóm tắt lịch sử cũ: {ctx['summary'] or '(chưa có)'}\n\n"
            f"Tin gần đây:\n{recent}\n\nHãy trả lời tin cuối của người dùng."
        )
        system = (
            "Bạn là trợ lý có bộ nhớ. Chỉ dùng hồ sơ, tóm tắt và tin gần đây được đưa ra; nếu hồ sơ "
            "có thông tin mới hơn thông tin cũ thì dùng thông tin mới. Không đoán điều chưa biết. "
            "Trả lời ngắn gọn bằng tiếng Việt."
        )
        if self.llm is not None:
            from langchain_core.messages import HumanMessage, SystemMessage

            reply = self.llm.invoke([SystemMessage(content=system), HumanMessage(content=prompt)])
            text = message_text(reply).strip()
            if not text:
                raise ValueError("model trả về rỗng")
            return text
        return claude_cli.complete(prompt, system)

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        ctx = self.compact_memory.context(self._key(user_id, thread_id))
        return (
            estimate_tokens(self.profile_store.read_text(user_id))
            + estimate_tokens(str(ctx["summary"]))
            + sum(estimate_tokens(m["content"]) for m in ctx["messages"])
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        low = message.casefold()
        if "?" not in message and not any(h in low for h in _ASK_HINTS):
            return "Mình đã ghi nhớ."
        facts = self._profile_facts(user_id)
        if any(k in low for k in ("là ai", "tóm tắt", "mô tả mình")):
            wanted = [f for f in PROFILE_FIELDS if f in facts]
        else:
            wanted = [f for pattern, f in _QUESTION_FIELDS if re.search(pattern, low)]
        known = [f"{PROFILE_FIELDS[f]}: {facts[f]}" for f in wanted if f in facts]
        missing = [PROFILE_FIELDS[f] for f in wanted if f not in facts]
        if not wanted:
            return "Bạn muốn mình nhắc lại thông tin nào?"
        reply = ("Theo hồ sơ của bạn, " + "; ".join(known) + ".") if known else ""
        if missing:
            reply += f" Mình chưa có thông tin về: {', '.join(missing)}."
        return reply.strip()

    def _maybe_build_langchain_agent(self):
        raise NotImplementedError
