from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}


def estimate_tokens(text: str) -> int:
    text = (text or "").strip()
    return 0 if not text else max(1, math.ceil(len(text) / 4))


# ---------- Bước 2: UserProfileStore ----------
@dataclass
class UserProfileStore:
    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id rỗng")
        slug = re.sub(r"[^\w-]+", "_", user_id.strip()).strip("._") or "user"
        digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:10]
        root = Path(self.root_dir).resolve()
        path = (root / f"{slug[:40]}-{digest}" / "User.md").resolve()
        if not path.is_relative_to(root):
            raise ValueError("user_id không an toàn")
        return path

    def read_text(self, user_id: str) -> str:
        p = self.path_for(user_id)
        return p.read_text(encoding="utf-8") if p.exists() else ""

    def write_text(self, user_id: str, content: str) -> Path:
        p = self.path_for(user_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return p

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        text = self.read_text(user_id)
        if search_text not in text:
            return False
        self.write_text(user_id, text.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        p = self.path_for(user_id)
        return p.stat().st_size if p.exists() else 0

# ---------- Bước 3: extract_profile_updates ----------
_NOISE = re.compile(r"chỉ là|câu đùa|đùa thôi|nói đùa|đi họp|họp ở|công tác|ví dụ cũ|ví dụ như", re.I)
_HEDGE = re.compile(r"hình như|chắc là|có lẽ|có thể|nghe nói|không chắc|đoán là|tạm thời", re.I)
_CORRECTION = re.compile(r"đính chính|giờ |hiện giờ|chuyển sang|không còn", re.I)
# Giá trị trông như phần của câu hỏi/liệt kê, không phải fact thật.
_BAD_VALUE = re.compile(r"\bgì\b|\bnào\b|yêu thích|style|trả lời mình", re.I)

# Từ vựng nghề (không phân biệt hoa thường). Danh từ tiếng Anh đứng cuối cụm ("backend engineer");
# danh từ tiếng Việt đứng đầu cụm ("kỹ sư phần mềm").
_PROF_EN = (
    "engineer|developer|dev|programmer|manager|designer|analyst|scientist|architect|tester|researcher|"
    "consultant|freelancer|founder|ceo|cto|teacher|doctor|nurse|lawyer|accountant|writer"
)
_PROF_EN_WEAK = "devops|mlops|sre"
_PROF_VI = (
    "kỹ sư|lập trình viên|giáo viên|giảng viên|bác sĩ|dược sĩ|y tá|luật sư|kế toán|nhà báo|nhà văn|"
    "nhà thiết kế|sinh viên|học sinh|nhân viên|chuyên viên|quản lý|trưởng nhóm|giám đốc|thiết kế|tài xế|đầu bếp"
)
_PROF_STOP = {"cho", "tại", "ở", "nữa", "và", "rồi", "từ", "của", "với", "để", "nhé", "thôi", "chứ", "mà", "nên"}
_PROF_CUE = re.compile(
    r"(?<!\w)(?:làm nghề|chuyển sang làm|chuyển sang|làm việc với vai trò|làm|nghề (?:của mình |của tôi )?(?:là|hiện tại là)|"
    r"công việc (?:của mình |của tôi )?là|là)\s+(?:một |1 |1 bạn )?",
    re.I,
)
_LOC_CUE = re.compile(
    r"(?<!\w)(nơi ở(?: hiện tại| hiện nay)?(?: của mình)?(?: là)?|sống ở|sống tại|chuyển (?:sang|về|đến|tới)(?: sống)?(?: ở)?|dọn (?:sang|về|đến|tới)(?: ở)?|ở)\s+",
    re.I,
)
_NAME_CUE = re.compile(r"(?<!\w)(tên (?:của )?(?:mình |tôi |em )?là|(?:gọi|kêu) (?:mình|tôi|em) là|(?:mình|tôi|em) là)\s+", re.I)
_STYLE = re.compile(
    r"(ngắn gọn|súc tích|từng bước|(?:\d+\s+)?bullet|ví dụ thực (?:tế|chiến)|có cấu trúc|chi tiết|đơn giản|thân thiện)", re.I
)
_DRINK_WORDS = r"(?:cà phê|cafe|trà|bia|nước|sinh tố|sữa|rượu|matcha|cacao|bubble tea|trà sữa)"
_DRINK = re.compile(
    r"(?:đồ uống (?:yêu thích|ruột)(?: của (?:mình|tôi|em))? là|thích uống|hay uống|vẫn uống|uống)\s+(" + _DRINK_WORDS + r"[^,.!;]*?)"
    r"(?:\s+(?:như|nhưng|rồi|vì|mỗi|vào|và)\b|[,.!;]|$)",
    re.I,
)
_FOOD = re.compile(
    r"(?:món ăn (?:yêu thích|khoái khẩu|ruột)(?: của (?:mình|tôi|em))? là|món yêu thích là|thích ăn|hay ăn|và ăn)\s+((?!uống)[^,.!;]+)",
    re.I,
)
_TECH = (
    r"(?:Python|AI|ML|MLOps|DevOps|RAG|LLM|NLP|data|dữ liệu|backend|frontend|Java|JavaScript|TypeScript|Rust|Go|C\+\+|"
    r"machine learning|deep learning|cloud|blockchain|bảo mật|security|robotics|agent)"
)
_INTEREST = re.compile(
    r"(?:quan tâm(?: nhiều)?(?: đến| tới)?|đam mê|(?<!giải )thích|đang học|yêu)\s+((?:" + _TECH + r")\b[^.!?;]*)", re.I
)
_PET_WORDS = r"(?:chó|mèo|corgi|poodle|husky|golden|cá|chim|thỏ|hamster|rùa|vẹt)"
_PET = re.compile(
    r"(?:nuôi|có)\s+(?:một |1 |hai |2 )?(?:con |bé |chú |em )?((?:" + _PET_WORDS + r")[^,.!;]*|[^,.!;]*\bcorgi[^,.!;]*)", re.I
)
_PET_OLD = re.compile(r"nuôi (?:một )?(?:bé |con )?([^,.!;]+)", re.I)
_NEG_BEFORE = re.compile(r"(?:chứ )?không (?:còn |hề |phải )?$|không còn $", re.I)
_NOT_RESIDENCE_BEFORE = re.compile(r"(?:làm|việc|học|họp|thực tập|ăn|uống|chơi|nằm|ngủ)\s+$", re.I)


def _capitalized_run(text: str, max_words: int = 4) -> str:
    """Các từ viết hoa liên tiếp ở đầu chuỗi ("Ngọc An", "Đà Lạt", "DũngCT Stress")."""
    words, out = text.split(), []
    for word in words[:max_words]:
        core = word.strip(",.;:!?\"'()")
        if core and core[0].isalpha() and core[0].isupper():
            out.append(core)
            if word != core and word[len(core):len(core) + 1] in ",.;:!?":
                break
        else:
            break
    return " ".join(out)


def _is_negated(sent: str, start: int) -> bool:
    return bool(_NEG_BEFORE.search(sent[max(0, start - 14):start]))


def _extract_location(sent: str) -> str | None:
    """Nơi ở hiện tại: bỏ địa danh bị phủ định ("không còn ở X"), lấy địa danh cuối cùng còn lại."""
    current = None
    for m in _LOC_CUE.finditer(sent):
        if _is_negated(sent, m.start()):
            continue
        rest = sent[m.end():]
        cue = m.group(1).casefold()
        known = [n for n, pos in find_known_locations(rest) if pos == 0]
        place = known[0] if known else _capitalized_run(rest, 3)
        if not place:
            continue
        # "làm ở Google", "học ở Bách Khoa": nơi làm/học, không phải nơi ở (chỉ áp cho địa danh lạ)
        if not known and _NOT_RESIDENCE_BEFORE.search(sent[max(0, m.start() - 12):m.start()]):
            continue
        # "chuyển sang MLOps engineer" là nghề, không phải nơi ở: địa danh lạ chỉ nhận khi cue nói rõ nơi ở/chuyển về
        if cue.startswith(("chuyển", "dọn")) and not known and not re.search(r"ở|sống|về|đến|tới", cue.replace("chuyển sang", "")):
            continue
        if re.match(rf"(?:{_PROF_EN})\b", rest.split(" ", 1)[-1] if " " in rest else "", re.I) and not known:
            continue
        current = place
    return current


def _profession_phrase(rest: str) -> str | None:
    tokens = rest.replace(",", " , ").replace(".", " . ").split()
    words = []
    for tok in tokens:
        if tok in {",", "."} or tok.casefold() in _PROF_STOP and words:
            break
        words.append(tok)
        if len(words) >= 5:
            break
    text = " ".join(words)
    for nouns in (_PROF_EN, _PROF_EN_WEAK):
        m = re.search(rf"(?<!\w)((?:[\w+#-]+\s+){{0,3}}?(?:{nouns})(?:\s+(?:{nouns}))*)\b", text, re.I)
        if m:
            return m.group(1).strip()
    m = re.match(rf"((?:{_PROF_VI})(?:\s+(?!{'|'.join(_PROF_STOP)}\b)[\w+#-]+){{0,2}})", text, re.I)
    return m.group(1).strip() if m else None


def _extract_profession(sent: str) -> str | None:
    current = None
    for m in _PROF_CUE.finditer(sent):
        if _is_negated(sent, m.start()):
            continue
        phrase = _profession_phrase(sent[m.end():])
        if phrase:
            current = phrase
    return current


def _extract_name(sent: str) -> str | None:
    for m in _NAME_CUE.finditer(sent):
        rest = sent[m.end():]
        name = _capitalized_run(rest, 4)
        if not name:
            continue
        if not m.group(1).casefold().startswith("tên") and _profession_phrase(rest):
            continue  # "mình là Python developer": nghề, không phải tên
        return name
    return None


def extract_profile_facts(message: str) -> dict[str, tuple[str, float]]:
    """Trích fact kèm độ tin cậy 0-1: {field: (giá trị, confidence)}.

    Đính chính ("đính chính", "giờ", "chuyển sang") = 1.0; khẳng định thường = 0.95;
    câu dè dặt ("hình như", "chắc là", "có thể", "nghe nói") = 0.4.
    """
    scored: dict[str, tuple[str, float]] = {}
    for sent in split_sentences(message):
        if sent.endswith("?") or _NOISE.search(sent):
            continue  # câu hỏi / nhiễu: bỏ hẳn
        low = sent.casefold()
        facts: dict[str, str] = {}

        if name := _extract_name(sent):
            facts["name"] = name
        if place := _extract_location(sent):
            facts["location"] = place
        if job := _extract_profession(sent):
            facts["profession"] = job

        cues = []
        if re.search(r"muốn|thích|hãy|trả lời|giải thích|style|phong cách", low):
            for c in _STYLE.findall(sent):
                if c.casefold() not in [x.casefold() for x in cues]:
                    cues.append(c)
        if cues:
            facts["response_style"] = ", ".join(cues)
        if m := _DRINK.search(sent):
            facts["favorite_drink"] = m.group(1).strip()
        if m := _FOOD.search(sent):
            facts["favorite_food"] = m.group(1).strip()
        if m := _INTEREST.search(sent):
            facts["interests"] = re.split(r"\s+và\s+(?:cà phê|chạy|nghe|cách)", m.group(1))[0].strip(" ,")
        if m := _PET.search(sent) or _PET_OLD.search(sent):
            facts["pet"] = m.group(1).strip()

        conf = 0.4 if _HEDGE.search(sent) else (1.0 if _CORRECTION.search(sent) else 0.95)
        for key, value in facts.items():
            if value and not _BAD_VALUE.search(value):
                scored[key] = (value, conf)
    return scored


def extract_profile_updates(message: str) -> dict[str, str]:
    """Mọi fact trích được (bỏ qua độ tin cậy); ngưỡng confidence do agent áp dụng."""
    return {k: v for k, (v, _) in extract_profile_facts(message).items()}


_SEP = " | "


def _clip(s: str, n: int = 110) -> str:
    s = normalize_text(s)
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    facts: list[str] = []    # câu chứa fact, có tiền tố "[f] ", giữ cũ → mới
    others: list[str] = []   # câu còn lại, cắt ngắn
    seen: set[str] = set()
    for m in messages:
        role = m.get("role", "")
        content = m.get("content", "")
        # summary cũ được truyền vào với role "summary": tách lại theo " | "
        parts = content.split(_SEP) if role == "summary" else split_sentences(content)
        for sent in parts:
            sent = normalize_text(sent)
            key = sent.casefold()
            if not sent or sent.endswith("?") or key in seen:
                continue
            seen.add(key)
            if role == "summary" and sent.startswith("[f] "):
                facts.append(sent)
            elif role != "summary" and extract_profile_updates(sent):
                facts.append("[f] " + _clip(sent))
            elif role == "summary":
                others.append(sent)
            else:
                others.append(_clip(sent, 60))
    items = facts[-max_items:]
    room = max_items - len(items)
    if room > 0:
        items += others[-room:]
    return _SEP.join(items)


# ---------- Bước 5: CompactMemoryManager ----------
@dataclass
class CompactMemoryManager:
    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _thread(self, thread_id: str) -> dict[str, object]:
        return self.state.setdefault(
            thread_id, {"messages": [], "summary": "", "compactions": 0}
        )

    def append(self, thread_id: str, role: str, content: str) -> None:
        t = self._thread(thread_id)
        t["messages"].append({"role": role, "content": content})
        keep = max(0, self.keep_messages)
        total = estimate_tokens(t["summary"]) + sum(
            estimate_tokens(m["content"]) for m in t["messages"]
        )
        if total > self.threshold_tokens and len(t["messages"]) > keep:
            cut = len(t["messages"]) - keep          # tránh lỗi [-0:] khi keep = 0
            old, t["messages"] = t["messages"][:cut], t["messages"][cut:]
            prior = [{"role": "summary", "content": t["summary"]}] if t["summary"] else []
            t["summary"] = summarize_messages(prior + old)
            t["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        t = self._thread(thread_id)
        return {
            "messages": list(t["messages"]),
            "summary": t["summary"],
            "compactions": t["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        return int(self.state.get(thread_id, {}).get("compactions", 0))
