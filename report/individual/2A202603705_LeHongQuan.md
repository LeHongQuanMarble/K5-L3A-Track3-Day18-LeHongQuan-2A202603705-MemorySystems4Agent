# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Lê Hồng Quân
- MSSV: 2A202603705
- Link repo và commit code đã chạy: https://github.com/LeHongQuanMarble/K5-L3A-Track3-Day18-LeHongQuan-2A202603705-MemorySystems4Agent — **commit code đã chạy: `9b325dc`** (log trong `lab/results/` chạy trên đúng nội dung code của commit này)
- Môi trường: Python 3.12.3, Linux 7.0.0-38-generic, venv `.venv`; chỉ chạy offline cho phần bắt buộc.
- Lệnh chạy (từ root, bash, `set -o pipefail`):

```bash
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q   # lab/results/pytest-core.txt     : 27 passed
python lab/tools/test_lab.py lab/tests/student -q      # lab/results/pytest-student.txt  : 8 passed
python lab/src/benchmark.py                            # lab/results/benchmark.txt
python lab/tools/test_lab.py -q                        # toàn bộ: 55 passed
```

## Thiết kế CP1–CP3

**Ba lớp nhớ.** (1) Short-term: `CompactMemoryManager.state[thread]['messages']`. (2) Persistent: `User.md` mỗi user, do `UserProfileStore` quản lý. (3) Compact: khi context vượt ngưỡng, tin cũ được nén vào `summary`, giữ `keep_messages` tin cuối nguyên văn.

- **Estimator** (`estimate_tokens`, `memory_store.py`): `ceil(len(text.strip())/4)`, 0 cho chuỗi rỗng. Cả hai agent và benchmark dùng chung hàm này.
- **Đường dẫn an toàn** (`UserProfileStore.path_for`): thay ký tự ngoài `[\w-]` bằng `_`, thêm 10 ký tự sha256 của ID gốc để `a/b` và `a_b` không trùng file, rồi kiểm tra `is_relative_to(root)`; ID rỗng ném `ValueError`. `edit_text` thay đúng một lần, trả `False` nếu không thấy. `file_size` tính byte UTF-8.
- **Định dạng hồ sơ**: mỗi fact một dòng `- <Nhãn>: <giá trị>` theo `PROFILE_FIELDS`. Fact mới của một field thay đúng dòng cũ (correction); `response_style` cộng dồn vì người dùng nêu nhiều yêu cầu style.
- **Trích fact** (`extract_profile_updates` / `extract_profile_facts`): tách câu, bỏ câu hỏi (`?`) và câu nhiễu (`chỉ là`, `câu đùa`, `đi họp`…). Đính chính: với "không còn ở X, giờ chuyển sang ở Y" thì địa danh đứng ngay sau cụm phủ định là giá trị cũ và bị loại; với nghề, bỏ phần sau `chứ không` hoặc trước dấu phẩy sau `không còn`. Giá trị trông như phần câu hỏi/liệt kê (`gì`, `yêu thích`, `style`…) bị lọc bởi `_BAD_VALUE`.
- **Compact** (`summarize_messages`, `CompactMemoryManager.append`): câu có fact được đánh dấu `[f]` và ưu tiên giữ; summary cũ được đưa lại vào lần nén sau nên fact sống qua nhiều lần nén; mỗi mục bị cắt (110/60 ký tự) và tối đa 6 mục nên summary ngắn hơn phần lịch sử bị thay. Chỉ tăng `compactions` khi thật sự có tin cũ bị nén.
- **Baseline** (`agent_baseline.py`): `SessionState` theo `thread_id`; trả lời từ chính lịch sử thread; không có file hồ sơ. Prompt mỗi lượt = toàn bộ lịch sử cũ + tin hiện tại (đúng một lần), đo trước khi thêm tin mới.
- **Advanced** (`agent_advanced.py`, `_run_turn`): trích fact → ghi `User.md` → thêm tin user → đo prompt (profile + summary + recent) → sinh response từ file hồ sơ → thêm tin assistant → cộng counter. Khoá thread của compact là `user_id + \x1f + thread_id` nên hai user trùng tên thread vẫn tách biệt.

## Hai bảng benchmark CP4

Nguồn: `lab/results/benchmark.txt` (chạy hai lần, kết quả byte-by-byte giống nhau).

**Standard — 10 conversation, 101 lượt, 14 câu recall**

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3009 | 13580 | 0.00 | 0.00 | 0 | 0 |
| Advanced | 2737 | 19643 | 1.00 | 5.00 | 407 | 0 |

**Stress — 1 conversation, 16 lượt, 3 câu recall**

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2607 | 21919 | 0.00 | 0.00 | 0 | 0 |
| Advanced | 2638 | 8585 | 1.00 | 5.00 | 294 | 10 |

**Cách đo** (`benchmark.py`):
- **Recall** (`recall_points`): chuẩn hoá NFC + `casefold` cả câu trả lời và chuỗi kỳ vọng; đủ mọi chuỗi = 1, một phần = 0.5, không có = 0, `expected` rỗng = 0. Mỗi cột là trung bình theo câu recall.
- **Quality 0–5** (`heuristic_quality`): `5 × (số chuỗi kỳ vọng có mặt / tổng)`, trừ 1 điểm nếu câu trả lời dài hơn 400 ký tự, kẹp trong [0, 5]; câu trả lời rỗng = 0. Đây chỉ là so khớp chuỗi, không phải đánh giá ngữ nghĩa.
- **Phạm vi cộng**: token, prompt, compaction cộng trên mọi thread của suite — gồm cả training thread và từng thread recall (mỗi câu recall một thread mới tên `<conv>-recall-<i>`). `expected_contains` chỉ đi vào hàm chấm, agent chỉ nhận `question`.
- **Memory growth** = tổng byte `User.md` của mọi user trong suite sau trừ trước; Baseline luôn 0.
- **State sạch**: mỗi agent trong mỗi suite dùng `TemporaryDirectory` riêng và `dataclasses.replace(config, state_dir=...)`, tự dọn khi xong; hai lần chạy cho cùng kết quả (đã `cmp`).

## Phân tích và test CP5

- **Recall qua instance mới**: hồ sơ nằm trên đĩa, response đọc lại từ file nên `AdvancedAgent` tạo mới vẫn nhớ; Baseline recall 0.00 ở cả hai suite vì mọi câu hỏi nằm ở thread mới. Đây đúng là hành vi cần có của đối chứng, không phải lỗi.
- **Vì sao Advanced tốn prompt hơn ở hội thoại ngắn**: Standard có thread chỉ ~10 lượt nên chưa lần nào vượt ngưỡng nén (0 compaction), trong khi mỗi lượt Advanced còn phải gánh thêm cả file hồ sơ: 19643 so với 13580 prompt token. Tức là nén chưa mang lại lợi ích ở đây, và chi phí bộ nhớ (407 byte) là thật.
- **Thread dài**: ở Stress, Advanced nén 10 lần nên prompt chỉ 8585 so với 21919 của Baseline (~39%), trong khi vẫn recall 1.00. Agent tokens only gần bằng nhau (2638 so với 2607) vì chỉ đếm user + assistant của từng lượt, còn lịch sử lặp lại nằm ở cột prompt.
- **Giới hạn**: (1) token là ước lượng `len/4`, không phải hoá đơn API. (2) Recall so khớp chuỗi không bắt được response nêu cả giá trị cũ lẫn mới; vì vậy test correction kiểm tra cả giá trị cũ **không** xuất hiện và đối chiếu nội dung file `User.md`. (3) Summary có thể mất thông tin không được nhận là "fact" (chỉ fact khớp regex được ưu tiên; mục thừa vượt 6 bị bỏ). (4) Trích fact bằng regex chỉ phủ các cách nói trong dataset và test: nghề không kết thúc bằng `engineer/developer/…`, hoặc địa danh ngoài `KNOWN_LOCATIONS` sẽ không được nhận. (5) Offline là mô phỏng xác định, không đo chất lượng của LLM thật.

**Test cá nhân** (`lab/tests/student/test_agents.py`, log `lab/results/pytest-student.txt`: 8 passed; log core: `lab/results/pytest-core.txt`: 27 passed):
1. `test_user_markdown_read_write_edit`: tạo/đọc/sửa một lần/sửa không thấy trả `False`, kích thước theo byte UTF-8, hai user không lẫn, ID `../../etc/passwd` không thoát root, `a/b` ≠ `a_b`.
2. `test_compact_trigger`: ≥ 2 lần nén, đúng 2 tin cuối nguyên văn, summary giữ tên "Ngọc An" và ngắn hơn lịch sử bị thay, thread khác không bị ảnh hưởng.
3. `test_cross_session_recall`: Advanced instance mới + thread mới nhớ giá trị đã đính chính, **không** nêu "Đà Nẵng", đối chiếu `User.md`; Baseline nhớ cùng thread, quên thread mới, không tạo file; user khác không thấy hồ sơ.
4. `test_compact_reduces_prompt_load_on_long_thread`: prompt Advanced < 50% Baseline trên thread 31 lượt, có nén, và vẫn trả lời đúng tên sau khi tin đầu đã bị nén.

Ca ngoài dataset: `test_question_and_noise_do_not_overwrite_facts` (câu hỏi, nơi đi họp, câu đùa không ghi đè), `test_location_not_in_known_list_and_unclear_input_are_not_invented` (hỏi suông khi chưa biết gì không tạo hồ sơ và không bịa).

**Kiểm tra test có bắt được lỗi**: tôi cố ý phá code (mutation) 6 lần rồi chạy lại `lab/tests/student`: bỏ ghi summary, ưu tiên nhiễu thay fact trong summary, correction chỉ thêm dòng mới thay vì thay, bỏ ngưỡng confidence, tắt decay, dùng chung một session cho mọi thread. Cả 6 lần ít nhất một test fail.

**Một lỗi đã tìm được**: các test CP1 đã pass nhưng khi tôi chạy 10 conversation thật và tự chấm recall thì chỉ được 9,57/14. Nguyên nhân: `extract_profile_updates` nhận nhầm câu liệt kê ("đồ uống yêu thích và style trả lời…") thành `favorite_drink`, nhận "đây là phần sinh viên học được" thành nghề, và ghi đè style thay vì cộng dồn. Sửa: giới hạn `_DRINK` ở danh từ đồ uống, bỏ "là" trần khỏi `_PROF`, thêm `_BAD_VALUE`, cộng dồn style. Kiểm lại: recall Standard 14/14 (bảng trên). Ở bộ Stress, recall từng chỉ 0.67 vì hồ sơ lưu "bullet" thay vì "3 bullet"; sửa `_STYLE` thành `(?:\d+\s+)?bullet` và recall lên 1.00.

## Bonus và tự đánh giá

- **B1 — confidence threshold** (`extract_profile_facts` trả `(giá trị, confidence)`: đính chính 1.0, khẳng định thường 0.95, câu dè dặt "hình như/chắc là/có thể…" 0.4; `AdvancedAgent._update_profile` lọc theo `config.confidence_threshold`, mặc định 0.7). Đối chứng trong `test_bonus_confidence_threshold_blocks_hedged_facts`: ngưỡng 0.7 giữ "Huế" khi nghe "Hình như mình đang ở Đà Nẵng"; ngưỡng 0.0 thì bị ghi đè sai; đính chính rõ ràng vẫn vượt ngưỡng. Rủi ro: câu dè dặt nhưng đúng bị bỏ qua. Mức confidence là heuristic theo từ khoá, chưa hiệu chỉnh trên dữ liệu thật.
- **B2 — memory decay** (`AdvancedAgent(decay_seconds=..., clock=...)`; mặc định tắt nên benchmark không đổi). Khi bật, mỗi fact có dấu thời gian `<!-- t=... -->`, nhắc lại sẽ làm mới, quá hạn thì bị xoá khỏi `User.md` trước lượt kế. `test_bonus_memory_decay_is_deterministic` dùng đồng hồ giả: fact không nhắc lại bị quên, fact được nhắc lại còn, tắt decay thì không có dấu thời gian. Rủi ro: fact vẫn đúng (ví dụ tên) cũng bị quên nếu người dùng không nhắc lại; chưa phân biệt fact bền (tên) với fact dễ đổi (nơi ở).
- **B3 — live mode** (`claude_cli.py`, `live_compare.py`, đường live trong cả hai agent). Dùng `claude` CLI đã đăng nhập thay API key (`LAB_USE_CLAUDE_CLI=1`); **không** dùng `build_chat_model`/provider config và chưa thử LangChain (`.venv` chưa cài SDK), nên có thể không đủ tiêu chí "dùng provider config" của B3. Log: `lab/results/live-comparison.txt` (không có secret), bộ Stress, cả 19 lượt mỗi agent đều đi qua CLI (`modes` xác nhận, không fallback): offline Advanced prompt 8585 so với live 13026; Baseline offline 21919 so với live 48896; recall Advanced 1.00, Baseline 0.00 ở cả hai chế độ. Chi phí/rủi ro: ~232 giây cho 38 lượt; mỗi lượt gửi hồ sơ + lịch sử tới dịch vụ ngoài; kết quả không xác định; việc trích fact vẫn bằng regex (LLM chỉ sinh response). Chưa chạy bộ Standard ở chế độ live.

**Tự chấm (dự kiến, người chấm quyết định)**: bắt buộc C1 5/5, C2 10/10, C3 15/15, C4 10/10, C5 15/15, C6 10/10, C7 10/10, C8 10/10, C9 5/5, C10 10/10 → 100/100. Bonus (chấm riêng): B1 3/3, B2 2/3 (chưa phân biệt fact bền với fact dễ đổi), B3 2/4 (dùng Claude CLI, không dùng provider config). Phần còn thiếu: trích fact bằng regex hẹp; chưa chạy live cho Standard; chưa thử LangChain/`build_chat_model`.

## AI, tài liệu tham khảo và khó khăn

- **AI**: dùng Claude Code (Sonnet 5.5) để hướng dẫn từng checkpoint, viết và chạy thử code/test, và tạo bản nháp báo cáo này. Tôi tự đối chiếu bằng cách chạy test, đọc file `User.md` sau khi chạy dataset, phá code có chủ đích để xem test có fail không, và chạy `check_frozen.py` (39/39 OK, không sửa file khoá).
- **Tài liệu**: `docs/CHECKPOINTS.md`, `docs/contracts.md`, `docs/RUBRIC.md`, `docs/student_guide.md`, dataset trong `lab/raw-data/`.
- **Khó khăn**: lỗi dán code làm lặp `from __future__ import annotations` giữa file (SyntaxError, không chạy được test); regex trích fact ghi nhầm câu liệt kê; cân bằng giữa "summary ngắn" và "không mất fact".
- **Quyết định tự giải thích được**: khoá session theo `user_id + thread_id` cho Advanced nhưng chỉ `thread_id` cho Baseline (benchmark dùng tên thread duy nhất nên không lẫn); không cộng riêng tin hiện tại vào prompt vì nó đã nằm trong recent; decay mặc định tắt để bảng benchmark là phép đo của lõi bắt buộc.
