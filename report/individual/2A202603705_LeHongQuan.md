# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Lê Hồng Quân
- MSSV: 2A202603705
- Link repo và commit code đã chạy: https://github.com/LeHongQuanMarble/K5-L3A-Track3-Day18-LeHongQuan-2A202603705-MemorySystems4Agent — **commit code đã chạy: `b2d4478`** (log trong `lab/results/` chạy trên đúng nội dung code của commit này)
- Môi trường: Python 3.12.3, Linux 7.0.0-38-generic, venv `.venv`; chỉ chạy offline cho phần bắt buộc.
- Lệnh chạy (từ root, bash, `set -o pipefail`):

```bash
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q   # lab/results/pytest-core.txt     : 27 passed
python lab/tools/test_lab.py lab/tests/student -q -rs # lab/results/pytest-student.txt  : 30 passed, 4 skipped (venv lõi không có SDK LangChain)
# trong venv có langchain/langgraph: lab/results/pytest-student-live-sdk.txt : 34 passed
python lab/src/benchmark.py                            # lab/results/benchmark.txt
python lab/tools/test_lab.py -q                        # toàn bộ: 77 passed, 4 skipped
```

## Thiết kế CP1–CP3

**Ba lớp nhớ.** (1) Short-term: `CompactMemoryManager.state[thread]['messages']`. (2) Persistent: `User.md` mỗi user, do `UserProfileStore` quản lý. (3) Compact: khi context vượt ngưỡng, tin cũ được nén vào `summary`, giữ `keep_messages` tin cuối nguyên văn.

- **Estimator** (`estimate_tokens`, `memory_store.py`): `ceil(len(text.strip())/4)`, 0 cho chuỗi rỗng. Cả hai agent và benchmark dùng chung hàm này.
- **Đường dẫn an toàn** (`UserProfileStore.path_for`): thay ký tự ngoài `[\w-]` bằng `_`, thêm 10 ký tự sha256 của ID gốc để `a/b` và `a_b` không trùng file, rồi kiểm tra `is_relative_to(root)`; ID rỗng ném `ValueError`. `edit_text` thay đúng một lần, trả `False` nếu không thấy. `file_size` tính byte UTF-8.
- **Định dạng hồ sơ**: mỗi fact một dòng `- <Nhãn>: <giá trị>` theo `PROFILE_FIELDS`. Fact mới của một field thay đúng dòng cũ (correction); `response_style` cộng dồn vì người dùng nêu nhiều yêu cầu style.
- **Trích fact** (`extract_profile_facts` / `extract_profile_updates`): tách câu, bỏ câu hỏi (`?`) và câu nhiễu (`chỉ là`, `câu đùa`, `đi họp`…). Không còn phụ thuộc danh sách địa danh/nghề cố định: nơi ở lấy cụm từ viết hoa sau cue (`ở`, `sống ở`, `chuyển về/sang sống ở`, `nơi ở hiện tại là`), nên "Thanh Hóa", "Long Xuyên" cũng nhận được; `làm ở Google`/`ở nhà` bị loại. Nghề nhận theo từ vựng danh từ nghề tiếng Anh (`engineer, developer, scientist, designer…`, cụm nhiều danh từ như "freelancer designer") và tiếng Việt (`kỹ sư, giáo viên, lập trình viên, bác sĩ…`). Tên theo cue `tên (mình) là`/`mình là` + cụm viết hoa, và "mình là Python developer" không bị nhầm thành tên. Đính chính: fact đứng ngay sau cụm phủ định (`không còn ở X`, `chứ không còn là Y`) bị loại, lấy fact cuối còn lại. Giá trị trông như phần câu hỏi/liệt kê (`gì`, `yêu thích`, `style`…) bị lọc bởi `_BAD_VALUE`. Mỗi fact kèm confidence (xem B1).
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
| Advanced | 2638 | 8487 | 1.00 | 5.00 | 294 | 8 |

**Cách đo** (`benchmark.py`):
- **Recall** (`recall_points`): chuẩn hoá NFC + `casefold` cả câu trả lời và chuỗi kỳ vọng; đủ mọi chuỗi = 1, một phần = 0.5, không có = 0, `expected` rỗng = 0. Mỗi cột là trung bình theo câu recall.
- **Quality 0–5** (`heuristic_quality`): `5 × (số chuỗi kỳ vọng có mặt / tổng)`, trừ 1 điểm nếu câu trả lời dài hơn 400 ký tự, kẹp trong [0, 5]; câu trả lời rỗng = 0. Đây chỉ là so khớp chuỗi, không phải đánh giá ngữ nghĩa.
- **Phạm vi cộng**: token, prompt, compaction cộng trên mọi thread của suite — gồm cả training thread và từng thread recall (mỗi câu recall một thread mới tên `<conv>-recall-<i>`). `expected_contains` chỉ đi vào hàm chấm, agent chỉ nhận `question`.
- **Memory growth** = tổng byte `User.md` của mọi user trong suite sau trừ trước; Baseline luôn 0.
- **State sạch**: mỗi agent trong mỗi suite dùng `TemporaryDirectory` riêng và `dataclasses.replace(config, state_dir=...)`, tự dọn khi xong; hai lần chạy cho cùng kết quả (đã `cmp`).

## Phân tích và test CP5

- **Recall qua instance mới**: hồ sơ nằm trên đĩa, response đọc lại từ file nên `AdvancedAgent` tạo mới vẫn nhớ; Baseline recall 0.00 ở cả hai suite vì mọi câu hỏi nằm ở thread mới. Đây đúng là hành vi cần có của đối chứng, không phải lỗi.
- **Vì sao Advanced tốn prompt hơn ở hội thoại ngắn**: Standard có thread chỉ ~10 lượt nên chưa lần nào vượt ngưỡng nén (0 compaction), trong khi mỗi lượt Advanced còn phải gánh thêm cả file hồ sơ: 19643 so với 13580 prompt token. Tức là nén chưa mang lại lợi ích ở đây, và chi phí bộ nhớ (407 byte) là thật.
- **Thread dài**: ở Stress, Advanced nén 8 lần nên prompt chỉ 8487 so với 21919 của Baseline (~39%), trong khi vẫn recall 1.00. Agent tokens only gần bằng nhau (2638 so với 2607) vì chỉ đếm user + assistant của từng lượt, còn lịch sử lặp lại nằm ở cột prompt.
- **Giới hạn**: (1) token là ước lượng `len/4`, không phải hoá đơn API. (2) Recall so khớp chuỗi không bắt được response nêu cả giá trị cũ lẫn mới; vì vậy test correction kiểm tra cả giá trị cũ **không** xuất hiện và đối chiếu nội dung file `User.md`. (3) Summary có thể mất thông tin không được nhận là "fact" (chỉ fact khớp regex được ưu tiên; mục thừa vượt 6 bị bỏ). (4) Trích fact vẫn là luật (regex + từ vựng nghề/đồ uống/thú cưng), không phải mô hình ngôn ngữ: nó nhận được địa danh/nghề ngoài dataset (15 ca kiểm tra trong test) nhưng nghề/đồ uống/món ăn ngoài từ vựng, tên riêng viết thường hay câu quá ẩn ý vẫn có thể bị bỏ sót. (5) Offline là mô phỏng xác định, không đo chất lượng của LLM thật.

**Test cá nhân** (`lab/tests/student/test_agents.py`; log `lab/results/pytest-student.txt`: 30 passed, 4 skipped vì venv lõi không cài SDK LangChain; `lab/results/pytest-student-live-sdk.txt` trong venv có SDK: 34 passed; log core `lab/results/pytest-core.txt`: 27 passed):
1. `test_user_markdown_read_write_edit`: tạo/đọc/sửa một lần/sửa không thấy trả `False`, kích thước theo byte UTF-8, hai user không lẫn, ID `../../etc/passwd` không thoát root, `a/b` ≠ `a_b`.
2. `test_compact_trigger`: ≥ 2 lần nén, đúng 2 tin cuối nguyên văn, summary giữ tên "Ngọc An" và ngắn hơn lịch sử bị thay, thread khác không bị ảnh hưởng.
3. `test_cross_session_recall`: Advanced instance mới + thread mới nhớ giá trị đã đính chính, **không** nêu "Đà Nẵng", đối chiếu `User.md`; Baseline nhớ cùng thread, quên thread mới, không tạo file; user khác không thấy hồ sơ.
4. `test_compact_reduces_prompt_load_on_long_thread`: prompt Advanced < 50% Baseline trên thread 31 lượt, có nén, và vẫn trả lời đúng tên sau khi tin đầu đã bị nén.

Ca ngoài dataset: `test_question_and_noise_do_not_overwrite_facts`; `test_location_not_in_known_list_and_unclear_input_are_not_invented`; `test_extraction_generalizes_beyond_dataset` (15 câu: tên đầy đủ, địa danh ngoài danh sách, nghề tiếng Việt/Anh, đồ uống + món ăn trong một câu, thú cưng, "mình là Python developer" không thành tên, "làm ở Google"/"ở nhà" không thành nơi ở, câu hỏi); `test_extraction_handles_unknown_city_and_correction` (địa danh lạ + đính chính nghề qua hai lượt).

**Kiểm tra test có bắt được lỗi**: tôi cố ý phá code (mutation) 6 lần rồi chạy lại `lab/tests/student`: bỏ ghi summary, ưu tiên nhiễu thay fact trong summary, correction chỉ thêm dòng mới thay vì thay, bỏ ngưỡng confidence, tắt decay, dùng chung một session cho mọi thread. Cả 6 lần ít nhất một test fail.

**Một lỗi đã tìm được**: các test CP1 đã pass nhưng khi tôi chạy 10 conversation thật và tự chấm recall thì chỉ được 9,57/14. Nguyên nhân: `extract_profile_updates` nhận nhầm câu liệt kê ("đồ uống yêu thích và style trả lời…") thành `favorite_drink`, nhận "đây là phần sinh viên học được" thành nghề, và ghi đè style thay vì cộng dồn. Sửa: giới hạn `_DRINK` ở danh từ đồ uống, bỏ "là" trần khỏi `_PROF`, thêm `_BAD_VALUE`, cộng dồn style. Kiểm lại: recall Standard 14/14 (bảng trên). Lỗi thứ hai (live): lần chạy live đầu cho `modes` toàn `offline` dù đã bật CLI — nguyên nhân là `.env` có `ANTHROPIC_API_KEY` được nạp vào môi trường và `claude` CLI dùng key đó (hết credit) thay vì đăng nhập sẵn; agent âm thầm quay về offline. Sửa: `claude_cli.complete` bỏ các biến `ANTHROPIC_*` khỏi môi trường của CLI. Kiểm lại: `live-comparison.txt` có `modes` = 19 lượt `langchain` cho mỗi agent. (Bộ đếm `ModeCounter` trong `live_compare.py` sinh ra chính là để không nhầm lượt fallback là live.) Ở bộ Stress, recall từng chỉ 0.67 vì hồ sơ lưu "bullet" thay vì "3 bullet"; sửa `_STYLE` thành `(?:\d+\s+)?bullet` và recall lên 1.00.

## Bonus và tự đánh giá

- **B1 — confidence threshold (+3).** `extract_profile_facts` trả `{field: (giá trị, confidence)}`: đính chính ("đính chính", "giờ", "chuyển sang", "không còn") 1.0; khẳng định thường 0.95; câu dè dặt ("hình như", "chắc là", "có lẽ", "có thể", "nghe nói", "không chắc") 0.4. `AdvancedAgent._update_profile` chỉ ghi fact có confidence ≥ `config.confidence_threshold` (mặc định 0.7, đổi qua `PROFILE_CONFIDENCE_THRESHOLD`). Bằng chứng trước/sau (`test_bonus_confidence_threshold_blocks_hedged_facts` + 5 ca trong `test_bonus_confidence_scores_separate_hedged_from_firm_statements`): ngưỡng 0.7 giữ "Huế" sau câu "Hình như mình đang ở Đà Nẵng"; ngưỡng 0.0 thì "Đà Nẵng" ghi đè sai; đính chính rõ ràng vẫn vượt ngưỡng. Trên dataset mẫu ngưỡng 0.7 không làm đổi bảng benchmark (recall vẫn 1.00). Rủi ro: câu dè dặt nhưng đúng bị bỏ qua; confidence là heuristic theo từ khoá, chưa hiệu chỉnh trên dữ liệu thật.
- **B2 — memory decay (+3).** `AdvancedAgent(decay_seconds=..., clock=..., decay_exempt=...)`, mặc định tắt nên benchmark không đổi. Khi bật: fact **dễ đổi** (nơi ở, nghề, style, mối quan tâm) có dấu thời gian `<!-- t=... -->`, nhắc lại sẽ làm mới (tần suất), quá hạn thì bị xoá khỏi `User.md` trước lượt kế; fact **bền** (tên, đồ uống/món ăn yêu thích, thú cưng) không bao giờ hết hạn. `test_bonus_memory_decay_is_deterministic` dùng đồng hồ giả: tên còn dù rất lâu sau; nơi ở được nhắc lại thì còn ở t=1120 nhưng hết hạn ở t=5000; nghề không nhắc lại thì quên và response nói "chưa có thông tin" thay vì bịa; tắt decay thì không có dấu thời gian. Ảnh hưởng tới recall: giảm fact lỗi thời nhưng có thể làm mất fact còn đúng nếu người dùng không nhắc lại (đánh đổi chính, giảm bớt nhờ nhóm fact bền); danh sách fact bền là lựa chọn thiết kế của tôi.
- **B3 — live mode (+4).** (1) *Provider config:* `live_model.get_live_chat_model` dùng `build_chat_model(config.model)` khi `.env` đặt `LLM_PROVIDER` + key (config.live_mode); Baseline dựng agent `create_agent` + `InMemorySaver` (chỉ nhớ theo thread), Advanced gọi model với prompt gồm `User.md` + summary + tin gần đây. Core test/benchmark vẫn offline và không cần SDK/key (import lazy, `force_offline=True`). (2) *Không cần API key:* `LAB_USE_CLAUDE_CLI=1` dùng `ChatClaudeCLI` (bọc `claude -p`, không tool-calling) qua cùng đường LangChain. (3) *Đối chứng offline/live:* `lab/results/live-comparison.txt` (bộ Stress, `modes` xác nhận 19/19 lượt mỗi agent đều qua LangChain): Advanced prompt offline 8487 so với live 12830 (response live dài hơn nên nén 28 lần so với 8); Baseline 21919 so với 47384; recall Advanced 1.00 và Baseline 0.00 ở cả hai chế độ. (4) *Lỗi/credit:* `lab/results/provider-anthropic-check.txt` (key đã loại) — `build_chat_model` dựng được `ChatAnthropic` từ provider config nhưng API trả HTTP 400 "credit balance is too low"; agent bắt lỗi và quay về offline (`mode: offline`), không sập và không đếm đôi lượt (`test_bonus_advanced_live_failure_falls_back_without_double_counting`). Vì vậy **chưa có log chạy thật qua provider Anthropic bằng API key**; phần provider config được kiểm chứng bằng model giả có ghi lại prompt (`test_bonus_advanced_live_prompt_carries_profile_across_threads`, `test_bonus_baseline_langchain_agent_remembers_only_within_thread`) và bằng lần dựng model + lỗi credit nói trên. Chi phí/rủi ro: ~246 giây cho 38 lượt; mỗi lượt gửi hồ sơ + lịch sử tới dịch vụ ngoài; kết quả không xác định; việc trích fact vẫn bằng luật (LLM chỉ sinh response); chưa chạy live cho bộ Standard; chưa có tool đọc/ghi `User.md` cho model có tool-calling.

**Tự chấm (dự kiến, người chấm quyết định)**: bắt buộc C1 5/5, C2 10/10, C3 15/15, C4 10/10, C5 15/15, C6 10/10, C7 10/10, C8 10/10, C9 5/5, C10 10/10 → 100/100. Bonus (chấm riêng): B1 3/3, B2 3/3, B3 3–4/4 (dùng provider config + live thật qua CLI; chưa có log live bằng API key vì hết credit). Phần còn thiếu: trích fact là luật chứ không phải LLM; live chưa chạy cho Standard; chưa có tool-calling cho `User.md`.

## AI, tài liệu tham khảo và khó khăn

- **AI**: dùng Claude Code (Sonnet 5.5) để hướng dẫn từng checkpoint, viết và chạy thử code/test, và tạo bản nháp báo cáo này. Tôi tự đối chiếu bằng cách chạy test, đọc file `User.md` sau khi chạy dataset, phá code có chủ đích để xem test có fail không, và chạy `check_frozen.py` (39/39 OK, không sửa file khoá).
- **Tài liệu**: `docs/CHECKPOINTS.md`, `docs/contracts.md`, `docs/RUBRIC.md`, `docs/student_guide.md`, dataset trong `lab/raw-data/`.
- **Khó khăn**: key API hết credit nên không có log live bằng API; lỗi dán code làm lặp `from __future__ import annotations` giữa file (SyntaxError, không chạy được test); regex trích fact ghi nhầm câu liệt kê; cân bằng giữa "summary ngắn" và "không mất fact".
- **Quyết định tự giải thích được**: khoá session theo `user_id + thread_id` cho Advanced nhưng chỉ `thread_id` cho Baseline (benchmark dùng tên thread duy nhất nên không lẫn); không cộng riêng tin hiện tại vào prompt vì nó đã nằm trong recent; decay mặc định tắt để bảng benchmark là phép đo của lõi bắt buộc.
