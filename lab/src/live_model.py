"""Chọn chat model LangChain cho live mode (bonus B3).

Thứ tự ưu tiên:
1. `LAB_USE_CLAUDE_CLI=1` -> ChatClaudeCLI: bọc `claude -p`, dùng đăng nhập sẵn, không tốn API key/credit.
2. config.live_mode (LLM_PROVIDER + credentials trong .env) -> `build_chat_model(config.model)`,
   tức là đi qua provider config của lab (openai, gemini, anthropic, ollama, openrouter, custom).
3. Ngược lại trả None: agent chạy offline xác định.

Cần `langchain-core` (requirements-live.txt); import lazy nên core test/benchmark không cần SDK.
"""

from __future__ import annotations

import claude_cli
from model_provider import build_chat_model


def make_cli_chat_model():
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class ChatClaudeCLI(BaseChatModel):
        """Chat model LangChain tối giản gọi `claude -p` (không hỗ trợ tool calling)."""

        @property
        def _llm_type(self) -> str:
            return "claude-cli"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            system = "\n".join(str(m.content) for m in messages if m.type == "system") or "Bạn là trợ lý hữu ích."
            turns = [
                f"{'Người dùng' if m.type == 'human' else 'Trợ lý'}: {m.content}"
                for m in messages
                if m.type in {"human", "ai"}
            ]
            text = claude_cli.complete("\n".join(turns) + "\n\nHãy trả lời tin cuối của người dùng.", system)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    return ChatClaudeCLI()


def get_live_chat_model(config, force_offline: bool):
    """Trả về chat model LangChain hoặc None. Lỗi thiếu SDK/cấu hình -> None (quay về offline)."""
    if force_offline:
        return None
    try:
        if claude_cli.cli_enabled(force_offline):
            return make_cli_chat_model()
        if config.live_mode:
            return build_chat_model(config.model)
    except Exception:
        return None
    return None
