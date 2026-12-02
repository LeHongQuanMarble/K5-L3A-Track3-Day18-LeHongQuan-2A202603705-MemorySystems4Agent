from __future__ import annotations

from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates


def make_config(tmp_path: Path):
    """Config cô lập: state nằm trong tmp_path, ngưỡng compact thấp để nén xảy ra nhanh."""
    config = load_config(tmp_path)
    config.state_dir = tmp_path / "state"
    config.state_dir.mkdir(parents=True, exist_ok=True)
    config.compact_threshold_tokens = 80
    config.compact_keep_messages = 2
    return config


def text_of(agent, user, thread, message) -> str:
    return agent.reply(user, thread, message)["response"].casefold()


# ---------------------------------------------------------------- 4 test cốt lõi
def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("an") == ""                       # chưa có file: rỗng
    assert store.file_size("an") == 0

    path = store.write_text("an", "- Tên: Ngọc An\n- Nơi ở hiện tại: Đà Nẵng\n")
    assert path.exists() and path.name == "User.md"
    assert store.read_text("an") == "- Tên: Ngọc An\n- Nơi ở hiện tại: Đà Nẵng\n"

    assert store.edit_text("an", "Đà Nẵng", "Huế") is True   # sửa đúng một chỗ
    assert store.read_text("an") == "- Tên: Ngọc An\n- Nơi ở hiện tại: Huế\n"
    assert store.edit_text("an", "Hà Nội", "x") is False      # không thấy -> False, file giữ nguyên
    assert "Hà Nội" not in store.read_text("an")

    # kích thước tính theo byte UTF-8, không phải số ký tự
    assert store.file_size("an") == len(store.read_text("an").encode("utf-8"))
    # hai user không dùng chung file; ID độc hại không thoát khỏi thư mục profile
    store.write_text("binh", "- Tên: Bình\n")
    assert "Ngọc An" not in store.read_text("binh")
    assert store.path_for("../../etc/passwd").resolve().is_relative_to((tmp_path / "profiles").resolve())
    assert store.path_for("a/b") != store.path_for("a_b")


def test_compact_trigger(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    manager = CompactMemoryManager(config.compact_threshold_tokens, config.compact_keep_messages)
    manager.append("t", "user", "Mình tên là Ngọc An.")
    noise = [("Bối cảnh kỹ thuật để kiểm tra lịch sử dài. " * 8) + str(i) for i in range(12)]
    for text in noise:
        manager.append("t", "user", text)

    ctx = manager.context("t")
    assert ctx["compactions"] >= 2 and manager.compaction_count("t") == ctx["compactions"]
    # đúng keep_messages tin cuối, nguyên văn
    assert ctx["messages"] == [{"role": "user", "content": t} for t in noise[-2:]]
    # summary có nội dung, giữ fact cũ qua nhiều lần nén và ngắn hơn phần lịch sử bị thay
    assert "ngọc an" in ctx["summary"].casefold()
    assert estimate_tokens(ctx["summary"]) < sum(estimate_tokens(t) for t in noise[:-2])
    # thread khác không bị ảnh hưởng
    manager.append("other", "user", "ngắn")
    assert manager.compaction_count("other") == 0 and manager.context("other")["summary"] == ""


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    baseline = BaselineAgent(config, force_offline=True)
    for agent in (advanced, baseline):
        agent.reply("an", "hoc", "Mình tên là Ngọc An. Mình đang ở Đà Nẵng.")
        agent.reply("an", "hoc", "Mình không còn ở Đà Nẵng, giờ chuyển sang sống ở Huế.")

    # Advanced: instance mới + thread mới vẫn nhớ, và nhớ giá trị MỚI (correction)
    restarted = AdvancedAgent(config, force_offline=True)
    answer = text_of(restarted, "an", "thread-moi", "Mình tên gì và đang ở đâu?")
    assert "ngọc an" in answer and "huế" in answer
    assert "đà nẵng" not in answer                           # không nêu lại giá trị cũ
    profile = restarted.profile_store.read_text("an")        # đối chiếu với file, không chỉ response
    assert "Huế" in profile and "Đà Nẵng" not in profile

    # Baseline: cùng thread thì nhớ, thread mới thì quên và không tạo hồ sơ
    assert "ngọc an" in text_of(baseline, "an", "hoc", "Mình tên gì?")
    assert "ngọc an" not in text_of(baseline, "an", "thread-moi", "Mình tên gì?")
    assert baseline.memory_file_size("an") == 0

    # user khác không thấy hồ sơ của An
    assert "ngọc an" not in text_of(restarted, "binh", "thread-moi", "Mình tên gì?")


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    first = "Mình tên là Ngọc An."
    baseline.reply("an", "long", first)
    advanced.reply("an", "long", first)
    for i in range(30):
        text = ("Tin kỹ thuật dài về một hệ thống phần mềm. " * 8) + str(i)
        baseline.reply("an", "long", text)
        advanced.reply("an", "long", text)

    assert advanced.compaction_count("long") > 0 and baseline.compaction_count("long") == 0
    base_prompt, adv_prompt = baseline.prompt_token_usage("long"), advanced.prompt_token_usage("long")
    assert 0 < adv_prompt < 0.5 * base_prompt                # giảm rõ rệt, không chỉ "nhỏ hơn một chút"
    # giảm prompt không được làm mất fact: tên vẫn truy xuất được sau khi tin đầu đã bị nén
    assert "ngọc an" in text_of(advanced, "an", "long", "Mình tên gì?")


# ---------------------------------------------------------------- ca ngoài dataset
def test_question_and_noise_do_not_overwrite_facts(tmp_path: Path) -> None:
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply("an", "t", "Mình đang sống ở Huế. Mình làm backend engineer.")
    agent.reply("an", "t", "Mình có sống ở Hà Nội không?")                       # câu hỏi
    agent.reply("an", "t", "Hà Nội chỉ là nơi đi họp, mình không sống ở đó.")     # nhiễu
    agent.reply("an", "t", "Product manager chỉ là câu đùa, nghề mình vẫn là backend engineer.")
    profile = agent.profile_store.read_text("an")
    assert "Huế" in profile and "backend engineer" in profile
    assert "Hà Nội" not in profile and "product manager" not in profile.casefold()
    assert extract_profile_updates("Mình đang ở Huế phải không?") == {}


def test_location_not_in_known_list_and_unclear_input_are_not_invented(tmp_path: Path) -> None:
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    answer = text_of(agent, "moi", "t", "Mình tên gì và đang ở đâu?")   # chưa biết gì
    assert "chưa có thông tin" in answer
    assert agent.memory_file_size("moi") == 0                          # hỏi suông không tạo hồ sơ


# ---------------------------------------------------------------- bonus B1: confidence threshold
def test_bonus_confidence_threshold_blocks_hedged_facts(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.confidence_threshold = 0.7
    strict = AdvancedAgent(config, force_offline=True)
    strict.reply("an", "t", "Mình đang ở Huế.")
    strict.reply("an", "t", "Hình như mình đang ở Đà Nẵng.")             # dè dặt: confidence 0.4
    assert "Huế" in strict.profile_store.read_text("an")
    assert "Đà Nẵng" not in strict.profile_store.read_text("an")

    config.confidence_threshold = 0.0                                    # đối chứng: không lọc
    loose = AdvancedAgent(config, force_offline=True)
    loose.reply("binh", "t", "Mình đang ở Huế.")
    loose.reply("binh", "t", "Hình như mình đang ở Đà Nẵng.")
    assert "Đà Nẵng" in loose.profile_store.read_text("binh")            # không có ngưỡng -> bị ghi đè sai

    # đính chính rõ ràng (confidence 1.0) vẫn vượt ngưỡng
    strict.reply("an", "t", "Mình không còn ở Huế, giờ chuyển sang sống ở Hà Nội.")
    assert "Hà Nội" in strict.profile_store.read_text("an")


@pytest.mark.parametrize(
    "message, low_or_high",
    [
        ("Mình đang ở Huế.", "high"),
        ("Mình không còn ở Huế, giờ chuyển sang sống ở Hà Nội.", "high"),
        ("Hình như mình đang ở Huế.", "low"),
        ("Chắc là mình làm backend engineer.", "low"),
        ("Nghe nói mình sắp chuyển sang sống ở Vinh.", "low"),
    ],
)
def test_bonus_confidence_scores_separate_hedged_from_firm_statements(message: str, low_or_high: str) -> None:
    from memory_store import extract_profile_facts

    facts = extract_profile_facts(message)
    assert facts, message
    for _value, confidence in facts.values():
        assert (confidence >= 0.7) if low_or_high == "high" else (confidence < 0.7)


# ---------------------------------------------------------------- bonus B2: memory decay
def test_bonus_memory_decay_is_deterministic(tmp_path: Path) -> None:
    now = [1000.0]
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True, decay_seconds=100, clock=lambda: now[0])
    agent.reply("an", "t", "Mình tên là Ngọc An. Mình đang ở Huế. Mình làm backend engineer.")
    now[0] = 1050.0
    agent.reply("an", "t", "Mình đang ở Huế.")                            # nhắc lại -> làm mới nơi ở (tần suất)
    now[0] = 1120.0                       # nghề (t=1000) quá hạn; nơi ở (t=1050) còn; tên là fact bền, không decay
    answer = text_of(agent, "an", "moi", "Mình tên gì, đang ở đâu và làm nghề gì?")
    assert "ngọc an" in answer and "huế" in answer                     # fact bền + fact được làm mới còn nhớ
    assert "backend engineer" not in answer                             # fact dễ đổi không nhắc lại thì quên
    assert "chưa có thông tin về: nghề nghiệp hiện tại" in answer
    profile = agent.profile_store.read_text("an")
    assert "backend engineer" not in profile and "Ngọc An" in profile    # đã dọn khỏi file; fact bền còn
    assert "<!--" in profile                                             # có dấu thời gian cho fact dễ đổi
    assert "Ngọc An <!--" not in profile                                 # nhưng fact bền không có dấu

    now[0] = 5000.0                                                      # rất lâu sau: nơi ở cũng hết hạn, tên vẫn còn
    answer = text_of(agent, "an", "moi2", "Mình tên gì và đang ở đâu?")
    assert "ngọc an" in answer and "huế" not in answer

    # không bật decay thì không quên và không ghi dấu thời gian
    plain = AdvancedAgent(make_config(tmp_path / "p"), force_offline=True)
    plain.reply("an", "t", "Mình tên là Ngọc An. Mình đang ở Huế.")
    assert "<!--" not in plain.profile_store.read_text("an")


# ---------------------------------------------------------------- trích fact ngoài dataset
@pytest.mark.parametrize(
    "message, expected",
    [
        ("Chào, tôi tên là Nguyễn Văn An.", {"name": "Nguyễn Văn An"}),
        ("Mình sống ở Thanh Hóa và làm kỹ sư phần mềm.", {"location": "Thanh Hóa", "profession": "kỹ sư phần mềm"}),
        ("Mình chuyển về Đà Lạt rồi, làm giáo viên tiểu học.", {"location": "Đà Lạt", "profession": "giáo viên tiểu học"}),
        ("Mình không còn ở Huế nữa, giờ chuyển sang sống ở Long Xuyên.", {"location": "Long Xuyên"}),
        ("Mình làm data scientist cho một ngân hàng.", {"profession": "data scientist"}),
        ("Nghề của mình là lập trình viên.", {"profession": "lập trình viên"}),
        ("Mình thích uống trà đào và ăn phở.", {"favorite_drink": "trà đào", "favorite_food": "phở"}),
        ("Món ăn yêu thích của mình là bún chả.", {"favorite_food": "bún chả"}),
        ("Mình nuôi một con mèo tên Mướp.", {"pet": "mèo tên Mướp"}),
        ("Mình quan tâm đến machine learning và Rust.", {"interests": "machine learning và Rust"}),
        ("Mình là Python developer.", {"profession": "Python developer"}),       # không nhầm thành tên
        ("Mình làm freelancer designer.", {"profession": "freelancer designer"}),
        ("Mình hay làm ở Google nhưng ở nhà.", {}),                              # nơi làm/ở nhà không phải nơi ở
        ("Mình đang ở nhà.", {}),
        ("Mình có sống ở Vinh không?", {}),                                      # câu hỏi
    ],
)
def test_extraction_generalizes_beyond_dataset(message: str, expected: dict) -> None:
    assert extract_profile_updates(message) == expected


def test_extraction_handles_unknown_city_and_correction(tmp_path: Path) -> None:
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply("an", "t", "Mình sống ở Thanh Hóa và làm giáo viên.")          # địa danh ngoài KNOWN_LOCATIONS
    agent.reply("an", "t", "Mình không còn làm giáo viên nữa, giờ chuyển sang kỹ sư phần mềm.")
    answer = text_of(agent, "an", "moi", "Mình ở đâu và làm nghề gì?")
    assert "thanh hóa" in answer and "kỹ sư phần mềm" in answer and "giáo viên" not in answer


# ---------------------------------------------------------------- bonus B3: live qua LangChain (model giả, không cần mạng)
def _recording_model(reply: str = "Trả lời từ model giả."):
    pytest.importorskip("langchain_core")
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class RecordingModel(BaseChatModel):
        calls: list = []

        @property
        def _llm_type(self) -> str:
            return "recording"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.calls.append([(m.type, str(m.content)) for m in messages])
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])

    model = RecordingModel()
    model.calls = []
    return model


def test_bonus_live_model_selection_defaults_to_offline(tmp_path: Path) -> None:
    from live_model import get_live_chat_model

    config = make_config(tmp_path)
    assert get_live_chat_model(config, force_offline=True) is None
    assert get_live_chat_model(config, force_offline=False) is None      # không có LLM_PROVIDER/credentials/CLI


def test_bonus_advanced_live_prompt_carries_profile_across_threads(tmp_path: Path) -> None:
    model = _recording_model()
    config = make_config(tmp_path)
    offline = AdvancedAgent(config, force_offline=True)
    offline.reply("an", "hoc", "Mình tên là Ngọc An. Mình đang ở Huế.")      # học bằng đường offline xác định
    live = AdvancedAgent(config, force_offline=False, llm=model)
    result = live.reply("an", "thread-moi", "Mình tên gì?")
    assert result["mode"] == "langchain" and result["response"] == "Trả lời từ model giả."
    system, human = model.calls[-1][0], model.calls[-1][1]
    assert system[0] == "system" and human[0] == "human"
    assert "Ngọc An" in human[1] and "Huế" in human[1]                      # hồ sơ bền vững được đưa vào prompt
    assert live.token_usage("thread-moi") > 0 and live.prompt_token_usage("thread-moi") > 0


def test_bonus_advanced_live_failure_falls_back_without_double_counting(tmp_path: Path) -> None:
    pytest.importorskip("langchain_core")

    class Broken:
        def invoke(self, *_a, **_k):
            raise RuntimeError("hết credit")

    agent = AdvancedAgent(make_config(tmp_path), force_offline=False, llm=Broken())
    result = agent.reply("an", "t", "Mình tên là Ngọc An.")
    assert result["mode"] == "offline"
    assert [m["content"] for m in agent.compact_memory.context("an\x1ft")["messages"]][:1] == ["Mình tên là Ngọc An."]
    assert len(agent.compact_memory.context("an\x1ft")["messages"]) == 2     # user + assistant, không bị nhân đôi


def test_bonus_baseline_langchain_agent_remembers_only_within_thread(tmp_path: Path) -> None:
    pytest.importorskip("langgraph")
    pytest.importorskip("langchain")
    model = _recording_model()
    agent = BaselineAgent(make_config(tmp_path), force_offline=False, llm=model)
    assert agent.langchain_agent is not None
    agent.reply("an", "t1", "Mình tên là Ngọc An.")
    result = agent.reply("an", "t1", "Mình tên gì?")
    assert result["mode"] == "langchain"
    assert any("Ngọc An" in text for _, text in model.calls[-1])             # cùng thread: lịch sử được đưa vào
    agent.reply("an", "t2", "Mình tên gì?")
    assert not any("Ngọc An" in text for _, text in model.calls[-1])         # thread mới: không có lịch sử cũ
    assert agent.memory_file_size("an") == 0


def test_bonus_cli_chat_model_wraps_claude_cli(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("langchain_core")
    import claude_cli
    from live_model import make_cli_chat_model

    seen = {}

    def fake_complete(prompt, system, timeout=120):
        seen["prompt"], seen["system"] = prompt, system
        return "xin chào từ CLI"

    monkeypatch.setattr(claude_cli, "complete", fake_complete)
    reply = make_cli_chat_model().invoke([("system", "Hệ thống"), ("human", "Chào bạn")])
    assert reply.content == "xin chào từ CLI"
    assert seen["system"] == "Hệ thống" and "Chào bạn" in seen["prompt"]
