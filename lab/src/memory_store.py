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
_NAME = re.compile(r"(?:mình|tôi|em)?\s*tên (?:là|mình là)\s+([^\W\d_][\w ]{0,30}?)\s*(?:[,.!;]|$| và )", re.I)
_PROF = re.compile(
    r"(?:chuyển sang|làm)\s+((?:[A-Za-z][\w+-]*\s?){1,3}?"
    r"(?:engineer|developer|manager|designer|analyst|scientist|teacher|giáo viên|bác sĩ|sinh viên))",
    re.I,
)
_STYLE = re.compile(r"(ngắn gọn|(?:\d+\s+)?bullet|ví dụ thực (?:tế|chiến)|có cấu trúc)", re.I)
_DRINK = re.compile(
    r"(?:đồ uống yêu thích là|uống)\s+((?:cà phê|trà|bia|nước)[^,.!;]*?)(?:\s+(?:như|nhưng|rồi)\b|[,.!;]|$)", re.I
)
_FOOD = re.compile(r"món ăn yêu thích là\s+([^,.!;]+)", re.I)
_INTEREST = re.compile(r"(?:quan tâm(?: nhiều)? đến|thích)\s+((?:Python|AI)[^.!?;]*)", re.I)
_PET = re.compile(r"nuôi (?:một )?(?:bé |con )?([^,.!;]+)", re.I)
# Giá trị trông như phần của câu hỏi/liệt kê, không phải fact thật.
_BAD_VALUE = re.compile(r"\bgì\b|\bnào\b|yêu thích|style|trả lời mình", re.I)


_HEDGE = re.compile(r"hình như|chắc là|có lẽ|có thể|nghe nói|không chắc|đoán là|tạm thời", re.I)
_CORRECTION = re.compile(r"đính chính|giờ |hiện giờ|chuyển sang|không còn", re.I)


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

        if m := _NAME.search(sent):
            facts["name"] = m.group(1).strip()

        # nơi ở + đính chính
        locs = find_known_locations(sent)
        if locs and re.search(r"(?:ở|sống|chuyển (?:sang|về|đến))", low):
            old = set()
            for neg in re.finditer(r"không (?:còn |hề )?(?:sống |ở )", low):
                clause = sent[neg.end():].split(",")[0]
                old |= {n for n, _ in find_known_locations(clause)}
            new = [n for n, _ in locs if n not in old]
            if new:
                facts["location"] = new[-1]

        # nghề + đính chính: bỏ phần bị phủ định, chỉ xét phần còn lại
        if "chứ không" in low:
            prof_part = sent[: low.index("chứ không")]
        elif "không còn" in low:
            prof_part = sent.split(",", 1)[1] if "," in sent else ""
        else:
            prof_part = sent
        if m := _PROF.search(prof_part):
            facts["profession"] = m.group(1).strip()

        cues = []
        if re.search(r"muốn|thích|hãy|trả lời|style", low):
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
        if m := _PET.search(sent):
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
