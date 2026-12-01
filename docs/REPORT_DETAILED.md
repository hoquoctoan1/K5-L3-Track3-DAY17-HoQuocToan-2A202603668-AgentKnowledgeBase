# Báo cáo Lab Day 17 — Agent Knowledge Base

> Sao chép tệp này thành `REPORT.md` ở gốc repo. Tối đa 4 trang. Mỗi nhận định nên dẫn về một con số hoặc một câu hỏi cụ thể (`q11`, `q14`…).

**Họ tên:** Hồ Quốc Toản· **MSSV:** 2A202603668 · **Provider / model:** `LLM_PROVIDER=…`, `MODEL_STRONG=…`, `MODEL_FAST=…`

## 0. Đọc repo (mục 0.1)

1. Vì sao benchmark công bằng giữa các hệ thống? Token của các thread song song được cộng vào đâu?

   Các hệ thống được đánh giá trên cùng bộ câu hỏi và dùng cùng cấu hình `MODEL_STRONG` để tạo câu trả lời. Các hệ thống có retrieval dùng chung `generate()` và `ANSWER_SYSTEM` trong `kb/flat_rag.py`, với giới hạn đầu ra mặc định 500 token; khác biệt chủ yếu là cách tìm và tổ chức ngữ cảnh. `closed_book` là mốc không có retrieval, dùng prompt riêng nhưng vẫn cùng model strong và giới hạn 500 token. Các hệ thống có thể gọi thêm model fast/strong ở bước trung gian, nên số lời gọi và chi phí không nhất thiết bằng nhau. `run_one()` trong `kb/benchmark.py` tách thống kê trả lời khỏi thống kê chấm điểm, không cộng chi phí judge vào chi phí hệ thống.

   Mỗi thread có bộ đếm `Usage` riêng qua `threading.local()`. Trong `imap()`, thống kê của công việc ở thread con được lấy trong khối `finally`, rồi `_merge(parent, child)` cộng vào đối tượng `Usage` của thread gọi dưới khóa `_lock`. Các trường được cộng gồm số lời gọi, token vào/ra, lời gọi dùng cache, thời gian và token theo tầng `strong`/`fast`. `pmap()` dùng lại cơ chế này.

2. Metadata của một trang trong `data/raw/`; `prev/next`, `links`, `symbols` dùng ở phần nào?

   Header của một trang có `url` (địa chỉ gốc), `title` (tiêu đề), `section` (nhóm tài liệu), `prev`/`next` (slug trang trước/sau), `links` (các trang được liên kết) và `symbols` (tên API được nhắc qua anchor). Khi đọc bằng `read_page()`, chương trình bổ sung `slug` và phần thân `markdown`, đồng thời chuyển `links`/`symbols` thành danh sách.

   Trong Part 3, `tool_follow_links()` dùng `links` và `next` để gợi ý các trang agent có thể đọc tiếp; hàm hiện không sử dụng `prev`. Theo yêu cầu Part 5a, `next` tạo cạnh `NEXT`, `links` tạo cạnh `LINKS_TO`, còn `symbols` tạo các node API và cạnh `MENTIONS`, `MEMBER_OF` của lớp deterministic, không cần LLM. `prev`/`next` cũng được đưa vào danh sách liên kết để crawler tiếp tục duyệt site. Phần xây lớp deterministic hiện còn TODO, nên đây là vai trò theo thiết kế bài lab.

3. Các loại câu hỏi trong `questions.json`; loại nào bạn đoán flat RAG sẽ thua (ghi lại để đối chiếu ở mục 7)?

   Bộ 25 câu gồm: `single_hop` (13 câu, tra cứu trực tiếp), `multi_hop` (4 câu, nối nhiều thông tin), `cross_component` (3 câu, đối chiếu thành phần), `aggregation` (2 câu, tổng hợp), `conflict` (1 câu, đối chiếu nguồn mâu thuẫn) và `unanswerable` (2 câu, tài liệu không cung cấp đáp án).

   Dự đoán trước thí nghiệm: flat RAG dễ gặp khó ở `multi_hop`, `cross_component`, `aggregation` và `conflict`, vì chỉ lấy top-k chunk một lần, có thể thiếu một mắt xích hoặc chỉ lấy được một phía của thông tin. Ví dụ q06 cần kết hợp thông tin self links với cách tính chỉ số đồ thị; q14 cần đối chiếu thay đổi Timeline React và JavaScript; q11 cần tìm đủ các nguồn về phụ thuộc của PDF export để nhận ra mâu thuẫn. Với `unanswerable` (q24, q25), thách thức là nhận biết thiếu bằng chứng và từ chối thay vì suy đoán. Đây chưa phải kết luận flat kém hơn hệ thống nào; cần đối chiếu accuracy, recall và câu trả lời thực tế ở mục 7.

## 1. Khám phá corpus

| Section | Số trang |
|---|---:|
| `about` | 5 |
| `basics` | 8 |
| `best-practices` | 7 |
| `examples` | 13 |
| `features` | 12 |
| `graph-nexus` | 3 |
| `installing` | 10 |
| `integrations` | 6 |
| `site` | 1 |
| `timeline-js` | 24 |
| `timeline-react` | 21 |
| **Tổng** | **110** |

| Loại | File trong `data/raw/` | Số ký tự |
|---|---|---:|
| Dài nhất | `graph-nexus-timeline-js-api.md` | 41.246 |
| Ngắn nhất | `examples-teammessages.md` | 105 |

Độ dài được đo bằng số ký tự của phần `markdown`, không tính header metadata. Hai nhóm Timeline có tổng cộng 45/110 trang (40,9%).

**Trang gần trùng:** 16 cặp, liên quan đến 32 trang riêng biệt; tất cả là cặp giữa `timeline-js` và `timeline-react`. Phép đo chuyển nội dung thành chữ thường, tách từ bằng biểu thức `[a-z0-9]+`, tạo tập shingle 5 từ liên tiếp và tính Jaccard = kích thước giao / kích thước hợp. Chỉ so trang khác section, dùng ngưỡng ≥ 0,5. Ví dụ các cặp cùng chủ đề `handling-time`, `time-zones`, `entities` có Jaccard lần lượt 97,8%, 96,7%, 85,3%; độ giống cao không bảo đảm mọi chi tiết của hai trang đều tương đương.

**API symbol phổ biến:** đếm số trang có symbol trong metadata `symbols`; mỗi symbol chỉ tính một lần trên mỗi trang.

| Symbol | Số trang |
|---|---:|
| `Chart.load` | 12 |
| `Chart.layout` | 10 |
| `Chart.foreground` | 8 |
| `Chart.expand`, `Chart.setProperties`, `Chart.options`, `Chart.merge`, `Graph.neighbours` | 6 mỗi symbol |
| `Chart.serialize`, `Chart.filter` | 5 mỗi symbol |

**Nhận xét:** Độ dài trang chênh lệch từ 105 đến 41.246 ký tự nên việc chia chunk cần cân bằng giữa độ gọn và khả năng giữ đủ ngữ cảnh. Có 16 cặp trang gần trùng giữa Timeline JS và React, vì vậy các chunk tương tự có thể chiếm nhiều vị trí top-k mà không bổ sung nhiều thông tin. Những API phổ biến như `Chart.load` xuất hiện trên 12 trang, cho thấy chỉ khớp tên API chưa đủ để chọn đúng trang cho một nhu cầu cụ thể. Với câu hỏi cần ghép thông tin nhiều trang hoặc đối chiếu mâu thuẫn như q11 về PDF export, retrieval cần lấy đủ các nguồn liên quan thay vì chỉ một đoạn có từ khóa khớp.

## 2. Chunking, BM25, flat RAG

**Thiết lập:** so sánh trên 10 câu đầu theo thứ tự dữ liệu (q01–q10), tìm bằng BM25 với cùng tokenizer, k1=1,5, b=0,75; tắt embedding, không gọi LLM. `fixed` dùng size=1200, overlap=200; `heading` dùng max_chars=2000. Toàn corpus tạo 499 chunk fixed và 808 chunk heading. Đây là so sánh hai cấu hình mặc định, không tách riêng ảnh hưởng của kích thước chunk khỏi ảnh hưởng của cách chia. Top-6 tính theo chunk, nên nhiều kết quả có thể cùng thuộc một trang.

Trong bảng, bỏ tiền tố `graph-nexus-` ở tên trang cho gọn; tỷ lệ là số trang chuẩn có mặt trên tổng số trang chuẩn của câu hỏi.

| Câu hỏi | Gold page (tên rút gọn) | `fixed` top-6 có gold? | `heading` top-6 có gold? |
|---|---|---|---|
| q01 | integrations-webgl | Có, 1/1 | Có, 1/1 |
| q02 | integrations-webgl | Có, 1/1 | Có, 1/1 |
| q03 | basics-layout-basics | Có, 1/1 | Có, 1/1 |
| q04 | basics-combos; basics-layout-basics | Có đủ, 2/2 | Có đủ, 2/2 |
| q05 | features-self-links | Có, 1/1 | Có, 1/1 |
| q06 | features-self-links; features-graph-centrality | Có đủ, 2/2 | Có đủ, 2/2 |
| q07 | features-graph-centrality | Có, 1/1 | Có, 1/1 |
| q08 | basics-map-mode | Có, 1/1 | Có, 1/1 |
| q09 | basics-map-mode; basics-combos | Có một phần, 1/2 | Có một phần, 1/2 |
| q10 | features-3d-view; basics-map-mode | Có một phần, 1/2 | Có một phần, 1/2 |

**Kết quả:** cả hai cấu hình tìm được ít nhất một trang chuẩn ở 10/10 câu, đủ tất cả trang chuẩn ở 8/10 câu và có gold-page recall trung bình 90%. Chưa có bằng chứng heading tốt hơn fixed trên tập thử này; q09 và q10 cho thấy tìm được một nguồn liên quan vẫn có thể chưa đủ cho câu hỏi cần nhiều trang. Recall chỉ xác nhận trang nguồn xuất hiện, không bảo đảm đoạn lấy được chứa đúng bằng chứng hoặc model sẽ trả lời đúng; thí nghiệm này chưa đo accuracy của câu trả lời. Kết quả chi tiết được lưu tại `out/part2_retrieval.json`. Khi đối chiếu, dùng tên cuối đường dẫn của slug truy xuất vì `read_page()` hiện giữ cả đường dẫn trên Windows; chỉ chuẩn hóa trong phép đo, không dùng gold để chọn kết quả.

**Breadcrumb và tokenizer:** breadcrumb đưa tên trang và các heading cha vào `text` của mỗi chunk, giúp đoạn ngắn vẫn có từ khóa chỉ chủ đề khi BM25 lập chỉ mục. Tokenizer giữ tên API đầy đủ, đồng thời tách dấu chấm và camelCase, chẳng hạn `setMapMode` thành `setmapmode`, `set`, `map`, `mode`; nhờ đó câu hỏi dùng từ “map mode” có thể khớp tên API viết liền. Đây vẫn là khớp từ khóa, không tự hiểu mọi cách diễn đạt tương đương. RRF đã được triển khai để cộng điểm nghịch đảo thứ hạng khi kết hợp nhiều bộ tìm kiếm; thí nghiệm BM25 này không sử dụng RRF vì tắt embedding.

## 3. Agentic loop

**Thiết lập:** gọi OpenAI API mới cho từng lượt (`--fresh`, `LLM_NO_CACHE=1`), dùng `gpt-4.1-mini` cho judge và `gpt-4.1` cho generator, không dùng embedding hoặc tìm kiếm Internet. Bằng chứng chỉ lấy từ `data/raw/`; mọi lượt dưới đây có `cached_calls=0`. Agent mặc định tìm 4 chunk ban đầu, tối đa 4 lượt judge; flat tìm 6 chunk và gọi generator một lần. Số bước trong trace là số lượt judge, chưa tính tìm kiếm ban đầu và lần sinh câu trả lời cuối.

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| q01 — WebGL, mặc định | 1 | `answer` | Judge xác nhận đủ bằng chứng ngay lần đầu (`sufficient=true`) |
| q23 — combos, biến thể kiểm soát | 4 | `follow_links(basics-combos)` → `follow_links(basics-layout-basics)` → `open_page(basics-combos)` → `search(performance benefits of combos in layouts)` | Hết 4 bước, `sufficient=false`; các slug trong bảng đã bỏ tiền tố `graph-nexus-` |
| q24 — giá giấy phép, mặc định | 2 | `search(commercial Nexus license cost per developer seat)` → `search(Nexus commercial license pricing per developer seat)` | Lần search sau không thêm id mới: `stuck`; generator trả “The documentation does not cover this.” |
| q25 — Svelte, mặc định | 1 | `search(install Nexus in Svelte application)` | Không thêm id mới: `stuck`; generator cũng từ chối, `sufficient=false` |

**Phân biệt biến thể:** trong các lượt mặc định được dùng ở đây, judge không tự chọn `follow_links`. Để quan sát công cụ này, q23 được chạy riêng với chỉ một chunk ban đầu và prompt yêu cầu ưu tiên lần theo liên kết khi thiếu thông tin. Đây là thí nghiệm điều khiển chính sách, không chứng minh q23 bắt buộc cần `follow_links` hay đại diện cho hành vi mặc định. Hạn chế search chỉ đặt trong prompt, không khóa công cụ; ở bước cuối judge vẫn chọn search. Hai lần liệt kê liên kết chưa cung cấp bằng chứng “vì sao combos tăng tốc layout”; `open_page` mới đọc nội dung trang. Generator cuối cùng trả lời về giảm số phần tử cấp cao cần xử lý và bố trí `lens`, nhưng chưa có lượt judge đánh giá lại sau search cuối, nên cờ `sufficient` vẫn false.

**Chi phí đo bằng lời gọi và token API** (token vào/ra gồm cả judge ngữ cảnh và generator của agent; không có judge chấm điểm đáp án):

| Câu / cấu hình agent | Flat: calls; token vào/ra | Agentic: calls; token vào/ra | Agentic tăng thêm: calls; token vào/ra |
|---|---|---|---|
| q01, mặc định | 1; 550/30 | 2; 912/51 | +1; +362/+21 |
| q24, mặc định | 1; 906/7 | 3; 2.652/72 | +2; +1.746/+65 |
| q25, mặc định | 1; 815/7 | 2; 1.238/45 | +1; +423/+38 |
| q23, biến thể kiểm soát | 1; 1.082/116 | 5; 6.019/205 | +4; +4.937/+89 |

Trên ba câu mặc định, agent dùng tổng 7 lời gọi so với 3 của flat, tăng 2.531 token vào và 124 token ra. Với q01, hai câu trả lời cùng nêu `GraphNexus.webGLSupport()` nên việc judge thêm chưa thể hiện lợi ích về đáp án trong ví dụ này. Với q24/q25, cả hai hệ thống đều từ chối đúng hướng; agent tốn thêm lượt kiểm tra/tìm kiếm nhưng vẫn không thể bổ sung thông tin không có trong corpus. Không gộp biến thể q23 vào trung bình mặc định; chưa suy ra mức tăng accuracy tổng thể từ các trace nhỏ này. Token là lượng sử dụng do API trả về, không phải chi phí USD; giá strong và fast khác nhau.

Trace và câu trả lời đầy đủ: `out/part3_live.json` (mặc định), `out/part3_links_controlled_live.json` (biến thể). Chạy lại từ gốc repo bằng `python -X utf8 -m tools.experiment_agentic --ids q01,q24,q25 --fresh --output part3_live`; biến thể dùng `--ids q23 --fresh --link-first --output part3_links_controlled_live`. Lệnh ghi đè file kết quả tương ứng và gọi API mới. Test offline liên quan Part 2–3: 7 test pass. Khi kiểm tra thực nghiệm đã sửa `read_page()` dùng `Path(path).stem` để slug trên Windows khớp metadata liên kết; không sửa test hay câu hỏi.

## 4. Compiled wiki

**Triển khai và chạy:** hoàn thiện `page_notes()` (fast, JSON có lọc topic/fact), `find_near_duplicates()` (Jaccard shingle 5 từ, khác section, ngưỡng 0,5) và `compile_topic()` (strong, ghép fact kèm nguồn). Cả hai tầng dùng `gpt-6-luna`, `reasoning_effort=none`; gọi API thật, tắt cache, chỉ dùng corpus cục bộ. Bản thử 10 trang tạo 8 bài với 18 lời gọi, 13.368/5.612 token vào/ra, khoảng 0,0041 USD. Bản đầy đủ đọc 110 trang, tìm 16 bản sao, tạo đủ 22 bài chủ đề trong `data/wiki/`, cùng `index.md` và `_lint.md`. Kiểm tra cấu trúc: 110 ghi chú đều có fact/topic hợp lệ, 22 bài đều có trích nguồn và không phát hiện slug trích dẫn nằm ngoài corpus. Kiểm tra này chưa chứng minh từng fact đều chính xác; 2 test offline Part 4 pass.

**Dòng mâu thuẫn trong `data/wiki/export.md` (trích nguyên văn):**

> CONFLICT: The PDF export page says the PDF writer is built into Nexus and requires no additional dependencies, imports, or script tags [graph-nexus-features-pdf-export] vs the third-party libraries page says PDF export uses PDFKit and can also use SVG-to-PDFKit [graph-nexus-integrations-third-party-libraries]. The provided facts do not clarify whether those libraries are bundled internally or otherwise required by particular installations.

**Kiểm chứng:** `data/raw/graph-nexus-features-pdf-export.md`, mục Dependencies, ghi PDF writer tích hợp sẵn và không cần cài/import thêm. `data/raw/graph-nexus-integrations-third-party-libraries.md`, mục Runtime dependencies, lại ghi PDF export dùng PDFKit và có thể dùng SVG-to-PDFKit. Trang `data/raw/graph-nexus-about-security.md` còn ghi rõ PDF export yêu cầu import PDFKit và tùy chọn SVG-to-PDFKit. Vì vậy cần giữ cả hai phía của tài liệu, không tự chọn một khẳng định làm đúng. Lint thu được 15 dòng ứng viên, không phải 15 mâu thuẫn đã xác thực: ví dụ hai phát biểu về bấm người trong ví dụ team messages có cùng nghĩa nhưng vẫn bị gắn `CONFLICT`, và có dòng lint chỉ nói hai loại link không mâu thuẫn. Đây là giới hạn của model và bộ lọc lint dựa trên từ khóa.

**Chi phí index đầy đủ** từ `out/index_costs.json`: **132 lời gọi (110 fast + 22 strong), 202.120 token vào / 51.655 token ra**, khoảng **0,0460 USD** theo giá 0,10/0,50 USD trên một triệu token vào/ra. Tổng thời gian trong các lời gọi LLM là 473,7 giây; vì chạy song song, đây không phải thời gian đồng hồ của toàn tiến trình. Chi phí này không gồm bản thử 10 trang hay câu hỏi kiểm tra sau index; tổng hai lượt build khoảng 0,0502 USD trước lần hỏi thử. Đây là ước lượng theo giá cấu hình, không phải đối soát hóa đơn hoặc chiết khấu token cache phía nhà cung cấp.

**Hỏi thử:** “Does PDF export require any third-party library?” dùng 1 lời gọi mới, 1.707/81 token vào/ra. Đáp án có nêu hai nguồn trái nhau và chưa rõ cơ chế đóng gói thư viện, nhưng mở đầu bằng “Yes”, dễ khiến người đọc hiểu là đã chọn một phía; vì vậy vẫn cần kiểm tra chất lượng câu trả lời. Kết quả đầy đủ lưu ở `out/part4_pdf_answer.json`; cấu hình và số liệu build ở `out/part4_full_run.json`. Lệnh tái lập: `python -X utf8 -m tools.experiment_wiki --limit 10` rồi `python -X utf8 -m tools.experiment_wiki` (script bảo vệ ghi chú từng lượt, không tự ghi đè số liệu đã có). Wiki giúp trả chi phí tổng hợp trước và đưa các nguồn liên quan về một chủ đề, nhưng có nguy cơ tóm tắt thiếu hoặc báo mâu thuẫn giả; chưa kết luận wiki tốt hơn flat trước benchmark Part 7.

## 5. Knowledge graph

**Thiết lập:** triển khai ba lớp bắt buộc trong `kb/graph_build.py`; model `gpt-6-luna`, `reasoning_effort=none`, API thật, `LLM_NO_CACHE=1`, chỉ dùng `data/raw/`. Bản thử 10 trang lưu riêng trong `out/part5_smoke_10/`: 26 triple được giữ, 50 node, 76 cạnh, 10 lời gọi, 4.317/1.737 token vào/ra, khoảng 0,0013 USD. Bản đầy đủ trích lại toàn bộ 110 trang bằng 110 lời gọi mới: 138.833/54.636 token vào/ra, khoảng **0,0412 USD** theo giá cấu hình 0,10/0,50 USD mỗi triệu token. Không tính bản thử vào chi phí index đầy đủ.

**Đồ thị đầy đủ:** **1.027 node, 3.742 cạnh**. Lớp metadata tạo 398 node; lớp LLM bổ sung 629 node thực thể và tái dùng các node Symbol khớp tên. Lớp derived chỉ thêm cạnh, không thêm node.

| Loại node / quan hệ | Số lượng | Lớp |
|---|---|---|
| Node Page / Section / Symbol / Object | 110 / 11 / 266 / 11 | deterministic |
| Node Feature / Method / Option / Event | 132 / 64 / 115 / 26 | LLM, node mới |
| Node Library / Mode / Component / Value | 40 / 30 / 83 / 139 | LLM, node mới |
| Cạnh IN_SECTION / NEXT / LINKS_TO | 110 / 95 / 347 | deterministic |
| Cạnh MENTIONS / MEMBER_OF | 434 / 256 | deterministic |
| Cạnh CONFIGURED_BY / DEFAULT_IS / REQUIRES | 293 / 155 / 141 | LLM |
| Cạnh PART_OF / INCOMPATIBLE_WITH / ALTERNATIVE_TO | 85 / 37 / 30 | LLM |
| Cạnh IGNORES / REPLACED_BY | 19 / 15 | LLM |
| Cạnh MENTIONED_IN / RELATED | 1.089 / 636 | derived |

Tổng cạnh theo lớp: deterministic **1.242**, LLM **775**, derived **1.725**. `RELATED` lưu hai chiều; 636 cạnh tương ứng 318 cặp trang. Một thực thể có thể tham gia nhiều cạnh nhưng mỗi cặp thực thể–trang chỉ có một cạnh `MENTIONED_IN`.

**Bộ lọc triple:** từ **777 ứng viên**, giữ **775 (99,74%)**, loại **2 (0,26%)**. Mẫu số của các tỷ lệ sau là 777; lỗi phân loại theo thứ tự kiểm cấu trúc → quan hệ → evidence, không đếm hai lần một triple:

- Sai ontology/quan hệ: **1/777 = 0,13%**. Trang `graph-nexus-timeline-react-time-series-charts` trả `INCOMPATIBLE_WITH` ở trường `head_type` và thiếu trường `relation`, nên không có quan hệ hợp lệ.
- Sai evidence: **1/777 = 0,13%**. Triple `3D view —ALTERNATIVE_TO→ 2D` ở `examples-centrality` có evidence `2D 3D`, bị loại vì quá ngắn.
- Không có trang trả JSON không hợp lệ hoặc không phải mảng. Có **1 nhãn loại thực thể** không hợp lệ được đổi thành `Feature` theo hợp đồng hàm, không phải loại triple. Tỷ lệ giữ cao chỉ phản ánh bộ lọc hình thức và độ trùng từ, không phải precision ngữ nghĩa 99,74%.

**Ba triple hữu ích, đã đối chiếu trang gốc:**

1. `map mode —REQUIRES→ Leaflet`, nguồn `graph-nexus-about-security`: “Using map mode requires importing Leaflet as a third-party plugin.” Giúp xác định phụ thuộc cần cho chế độ bản đồ.
2. `view3d —INCOMPATIBLE_WITH→ map mode`, nguồn `graph-nexus-features-3d-view`: “Map mode is always 2D: `view3d` is ignored while a map is shown.” Hỗ trợ câu hỏi tương tác giữa hai chế độ như q10.
3. `PDF export —REQUIRES→ PDFKit`, nguồn `graph-nexus-about-security`: “Using PDF chart export requires importing PDFKit”. Hữu ích để giữ một phía của mâu thuẫn q11; không xem triple này là chân lý đã giải quyết bất đồng với trang PDF Export ở Part 4.

**Một triple sai lọt bộ lọc:** `PDF export —REQUIRES→ SVG-to-PDFKit`, nguồn `graph-nexus-about-security`, evidence “optionally SVG-to-PDFKit as third-party plugins.” Trang gốc nói SVG-to-PDFKit là **tùy chọn**, nhưng quan hệ `REQUIRES` biến nó thành bắt buộc. Triple vẫn lọt vì quan hệ thuộc danh mục cho phép, hai đầu không rỗng và trích dẫn là chuỗi có thật trong trang. `evidence_ok()` không kiểm tra nghĩa của “optionally”, chiều quan hệ hay việc bằng chứng có thực sự kéo theo khẳng định; cần kiểm tra tay hoặc thêm đánh giá ngữ nghĩa nếu muốn nâng chất lượng. Không sửa dữ liệu trích để che lỗi này.

**Kiểm tra và tái lập:** 4 test về deterministic, extraction, derived và lưu/đọc nguồn đều pass. Đọc lại `out/graph.json` xác nhận số node/cạnh, các nguồn và evidence của 775 triple. Thống kê/phản hồi bị loại nằm trong `out/part5_full_run.json`, phản hồi model nguyên bản ở `out/part5_raw/`, triple giữ lại ở `out/triples.jsonl`, chi phí ở `out/index_costs.json` (giữ cả mục wiki). Chạy thí nghiệm bằng `python -X utf8 -m tools.experiment_graph --limit 10` rồi bỏ `--limit` cho bản đầy đủ; script không tự trộn lượt đo với triple đã có. `python -X utf8 -m kb.viz --entity "map mode"` đã tạo `out/graph.html`, vùng xem có 235 node và 769 cạnh sau bộ lọc hiển thị, khác với toàn đồ thị. Chưa triển khai `SIMILAR_TO` vì là phần mở rộng; chất lượng trả lời GraphRAG sẽ đo ở Part 6–7.

## 6. GraphRAG

**Triển khai:** `seeds()` khớp nhãn thực thể theo ranh giới từ, ưu tiên nhãn dài và thêm trang từ top-3 chunk BM25; `expand()` BFS hai chiều, bỏ cạnh cấu trúc và không đi xuyên node bậc > 40 (trừ seed); `textualize()` xếp hạng tối đa 40 fact có nguồn/evidence rồi thêm chunk tốt nhất của từng trang trong tối đa 6 trang được chọn. `pages` gồm các trang được dẫn ở fact và đoạn văn thực sự có trong ngữ cảnh, nên có thể nhiều hơn 6. Hybrid bổ sung từ top-4 chunk flat nếu trang chưa có. Không dùng gold để chọn seed, mở rộng hay xếp hạng.

**Thí nghiệm q11:** cùng câu “Does PDF export in Nexus require any third-party library?”, cùng `gpt-6-luna`, `reasoning_effort=none`, chỉ BM25/corpus cục bộ. Bốn lời gọi API mới đều có `cached_calls=0`. Ba trang gold là `graph-nexus-features-pdf-export`, `graph-nexus-about-security`, `graph-nexus-integrations-third-party-libraries`.

Top-6 chunk flat đến từ sáu trang theo thứ tự: `integrations-third-party-libraries`, `about-security`, `basics-architecture`, `graph-nexus`, `features-chart-export`, `features-pdf-export` (các tên trừ `graph-nexus` được rút gọn bằng cách bỏ tiền tố `graph-nexus-`). Tuy đủ ba trang gold, chunk PDF Export được lấy là **Introduction**, không phải **Dependencies**; vì vậy recall theo trang không xác nhận đã lấy được phát biểu “không cần thư viện”.

Graph với cut-off đi tới **58 trang** trong đồ thị con; có đủ ba trang gold và các trang liên quan như `features-chart-export`, `installing-upgrading`, `installing-using-graph-nexus-with-plain-javascript`, `installing-using-graph-nexus-with-rollup`, `installing-using-graph-nexus-with-webpack`, `integrations-webgl`, cùng nhiều trang Timeline. Danh sách đầy đủ ở `out/part6_experiment.json`, trường `reached_pages`. Sau xếp hạng, ngữ cảnh graph trích fact từ 22 trang và gắn đoạn văn của 6 trang: PDF Export, Security, Using Nexus with Rollup, Graph Engine, Platforms and Dependencies, Importing Nexus. Ngữ cảnh giữ cả evidence PDF writer tích hợp không cần cài thêm và quan hệ cần PDFKit; tuy nhiên generator vẫn không đối chiếu hai phía.

| Hệ thống | Node / cạnh đã đi qua | Trang đã tới | Recall gold trong ngữ cảnh | Token API vào/ra |
|---|---|---:|---:|---:|
| Flat | Không dùng graph | Không áp dụng | 3/3 | 822/31 |
| Graph, cut-off 40 | 217/472 | 58 | 3/3 | 2.804/29 |
| Graph, bỏ cut-off | 349/1.030 | 90 | 3/3 | 2.804/26 |
| Hybrid, cut-off 40 | 217/472 | 58 | 3/3 | 2.833/35 |

**Bỏ hub cut-off:** trong thí nghiệm đặt ngưỡng 212, lớn hơn bậc lớn nhất của graph, giữ nguyên seed và hops=2. Số node tăng 132 (60,8%), số cạnh tăng 558 (118,2%), số trang tăng 58 → 90. Tuy nhiên, chuỗi ngữ cảnh graph cuối **giống hệt** bản cut-off vì giới hạn 40 fact/6 đoạn văn và thứ tự xếp hạng chọn cùng nội dung; token đầu vào API cũng bằng nhau. Các đáp án chỉ khác cách diễn đạt, đều trả “Yes” và viện dẫn PDFKit mà không nêu mâu thuẫn; không quan sát thấy cải thiện chất lượng ở câu này. Không thể suy rộng rằng bỏ cut-off luôn vô ích hoặc luôn làm tăng token LLM: nó làm tăng phạm vi duyệt trước bước giới hạn ngữ cảnh.

**Nhận xét:** trên q11, graph/hybrid chưa tốt hơn flat về xử lý mâu thuẫn, dù graph thực sự đưa cả hai phía vào ngữ cảnh và dùng nhiều token hơn. Đây là ví dụ recall cao vẫn trả lời thiếu yêu cầu: lỗi có thể nằm ở chunk được chọn, quan hệ trích sai hoặc generator không làm theo chỉ dẫn đối chiếu nguồn. Chưa chấm điểm bằng judge Part 7 và chưa kết luận về toàn bộ 25 câu. Đã kiểm tra BFS/hub, seed, cạnh song song, nguồn trong context và xuất dữ liệu thí nghiệm; lệnh tái lập là `python -X utf8 -m tools.experiment_graphrag` (script không tự ghi đè kết quả cũ).

## 7. Benchmark

**Thiết lập:** đủ 6 hệ thống × 25 câu = **150 cặp**, không lỗi hệ thống, không cache hit. Model fast/strong/generator/judge là `gpt-6-luna`, suy luận `none`, giá cấu hình 0,10/0,50 USD/triệu token vào/ra. Chạy API thật, không tìm kiếm Internet; 4 cặp smoke q01/q11 được giữ rồi chạy tiếp 146 cặp, cùng cấu hình. “Accuracy” dưới đây là trung bình điểm 0/0,5/1, không phải tỷ lệ câu đạt điểm tuyệt đối. Chi phí và calls trong bảng chỉ tính hệ thống trả lời, loại judge chấm điểm; tổng calls hệ thống là 183, chưa tính calls judge. Latency có biến động mạng/khởi động, không nên dùng một lượt để khẳng định tốc độ ổn định.

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 32% | 0% | 2.49 | 1.0 | 51 / 41 | 0.000026 | 0 |
| flat | 90% | 93% | 2.17 | 1.0 | 999 / 45 | 0.000123 | 0 |
| agentic | 90% | 92% | 4.79 | 2.3 | 2070 / 88 | 0.000251 | 0 |
| wiki | 78% | 100% | 1.67 | 1.0 | 2273 / 47 | 0.000250 | 0 |
| graph | 78% | 96% | 1.99 | 1.0 | 2752 / 48 | 0.000299 | 0 |
| hybrid | 78% | 98% | 2.07 | 1.0 | 2816 / 47 | 0.000305 | 0 |

**Theo loại câu:**

| type | closed_book | flat | agentic | wiki | graph | hybrid |
|---|---|---|---|---|---|---|
| aggregation (n=2) | 50% | 75% | 100% | 50% | 50% | 50% |
| conflict (n=1) | 50% | 50% | 50% | 100% | 50% | 50% |
| cross_component (n=3) | 50% | 83% | 100% | 67% | 67% | 83% |
| multi_hop (n=4) | 38% | 88% | 88% | 88% | 75% | 88% |
| single_hop (n=13) | 19% | 96% | 96% | 77% | 85% | 85% |
| unanswerable (n=2) | 50% | 100% | 50% | 100% | 100% | 50% |

**Diễn giải:** flat và agentic cùng 90%, cao hơn closed-book 32%; nhưng agentic tốn khoảng 2,05 lần chi phí mỗi câu và latency 4,79 so với 2,17 giây. Agentic hơn flat ở aggregation (100%/75%, q07: 1/0,5) và cross_component (100%/83%, q14: 1/0,5). Wiki thắng conflict nhờ q11 (1 so với 0,5 ở các hệ thống còn lại). Single-hop: flat/agentic cùng 96%; multi-hop: flat/agentic/wiki/hybrid cùng 87,5%; unanswerable: flat/wiki/graph cùng 100%, còn agentic/hybrid chỉ 50% vì bịa hướng dẫn Svelte ở q25. Wiki, graph, hybrid cùng 78% toàn bộ, không quan sát thấy graph thắng flat.

**Recall và accuracy:** wiki recall 100% nhưng accuracy 78%; q09 wiki có đủ trang chuẩn mà thiếu thông tin combos tự đóng khi vào map mode và mở lại khi trở về. Graph q11 recall 100% vẫn chỉ 0,5 vì không nêu mâu thuẫn, và graph q03 recall 100% vẫn điểm 0. Ngược lại q09 flat recall 50% vẫn điểm 1 vì trang đã lấy đủ ý trả lời. Recall theo trang không đo chính xác nội dung chunk, cũng không chứng minh model sử dụng đúng bằng chứng.

**Hòa vốn:** với N câu, tổng chi phí = I + N×c; N hòa vốn so với flat = I/(c_flat−c_system), chỉ có khi mẫu số dương. Tính c từ token/giá gốc để tránh sai số làm tròn từng dòng: flat 0,000122388 USD/câu; wiki 0,000250616; graph 0,000299124; hybrid 0,000304944. Index wiki I=0,0460 USD, graph/hybrid I=0,0412 USD. Cả ba có chi phí hỏi cao hơn flat, nên **không có điểm hòa vốn tài chính dương** trong cấu hình và phân bố câu hỏi này. Không suy rộng sang corpus, model hay workload khác.

**Kiểm đọc lại 5 câu:** trợ lý AI đối chiếu câu trả lời với expected và các trang nguồn liên quan, không gọi lại judge; đây không phải kiểm tra độc lập của người học. Đồng ý **4/5 = 80%**; điểm benchmark gốc không bị sửa. Người học cần tự đọc lại mẫu để xác nhận trước khi nộp.

| Hệ thống / câu | Judge | Kiểm đọc lại | Lý do |
|---|---:|---:|---|
| flat / q01 | 1.0 | 1.0 | Đúng tên API kiểm tra WebGL. |
| graph / q06 | 1.0 | 1.0 | Nêu đúng cả PageRank và degree không tính self links. |
| wiki / q11 | 1.0 | 1.0 | Nêu rõ mâu thuẫn và trích hai phía. |
| agentic / q14 | 1.0 | 0.5 | Đúng ý thay đổi giống nhau, nhưng thiếu chỉ dẫn trang React trỏ sang guide JS để xem đầy đủ; đánh giá lại 0,5. |
| closed_book / q24 | 1.0 | 1.0 | Không bịa giá, từ chối cung cấp số tiền chưa được xác thực. |

Judge và generator cùng model có thể chia sẻ lỗi, ưu tiên phong cách quen thuộc hoặc đáp án dài, và chấm không nhất quán mức đầy đủ như q14. Mẫu 5 câu nhỏ và được chọn có chủ đích, nên tỷ lệ đồng ý không đại diện toàn bộ 150 kết quả. Với q11, đáp án khác lượt thử Part 6 cũng cho thấy đầu ra có biến động giữa các lần gọi.

**Bootstrap ghép cặp:** lấy mẫu lại 25 id có hoàn lại 1.000 lần, giữ cùng id cho cả hai hệ thống, seed=17; phân vị 2,5% và 97,5% của hiệu accuracy:

| Hiệu accuracy | Điểm % | CI 95% (điểm %) |
|---|---:|---|
| agentic-flat | 0 | [-10; 8] |
| wiki-flat | -12 | [-28; 2] |
| graph-flat | -12 | [-22; -4] |
| hybrid-flat | -12 | [-24; -2] |

Khoảng agentic−flat và wiki−flat chứa 0: chưa đủ bằng chứng phân biệt theo phép đo này. Khoảng graph−flat và hybrid−flat âm trong lần chạy, nghiêng về flat; đây là CI percentile có điều kiện theo tập câu/điểm judge, không kiểm soát nhiều phép so sánh và không bao gồm biến động model/judge giữa các lượt. Với 25 câu, tăng một đáp án từ 0 lên 1 chỉ đổi 4 điểm %, từ 0,5 lên 1 đổi 2 điểm %; không có một ngưỡng điểm % cố định áp dụng mọi so sánh.

**Tái lập/giới hạn:** `python -X utf8 -m kb.benchmark` chạy tiếp; `--report` chỉ tạo lại bảng, `python -X utf8 -m tools.analyze_benchmark` tính hòa vốn/bootstrap. Số liệu chi tiết ở `out/bench_results.jsonl`, `out/part7_analysis.json`, `out/part7_review.json`; bảng đầy đủ ở `out/benchmark.md`. `pytest -q` có 20 test pass. Chỉ có 25 câu trên một SDK hư cấu, một lượt cho mỗi cặp, model nhỏ không suy luận, judge cùng model và giá niêm yết cấu hình; chi phí không đối soát hóa đơn. Không sửa `tests/` hay `data/questions.json`.

## 8. Khuyến nghị

Với bộ tài liệu SDK này, tôi chọn flat BM25 làm mặc định vì accuracy 90% với chi phí hỏi thấp hơn các hệ thống có index LLM. Chỉ bật agentic khi cần tìm thêm nguồn: nó cải thiện q07/q14 nhưng chưa tăng điểm trung bình và có thể bịa ở q25. Wiki hữu ích để gom chủ đề và phát hiện mâu thuẫn q11, song cần kiểm chứng mất mát khi tóm tắt và cảnh báo giả. Graph phù hợp khi cần truy vết quan hệ có evidence; dữ liệu hiện tại chưa chứng minh lợi ích accuracy hay hòa vốn so với flat. Trước khi áp dụng cho công ty, cần kiểm tra thêm câu hỏi thực tế, cải thiện từ chối và dùng đánh giá độc lập.


## B? sung tr??c khi n?p

L?p SIMILAR_TO ?? ho?n th?nh v? ???c ki?m tra ri?ng; xem [SIMILAR_LAYER.md](SIMILAR_LAYER.md). Benchmark c? s? gi? nguy?n ?? kh?ng tr?n c?u h?nh.
