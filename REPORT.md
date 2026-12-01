# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Hồ Quốc Toản · **MSSV:** 2A202603668
**Cấu hình cuối:** OpenAI, `MODEL_STRONG=MODEL_FAST=gpt-6-luna`, suy luận `none`; giá 0,10/0,50 USD mỗi triệu token vào/ra. Các thí nghiệm trước Part 4 dùng GPT-4.1/4.1-mini, được ghi riêng. Bản phân tích dài: [docs/REPORT_DETAILED.md](docs/REPORT_DETAILED.md). Một số slug dưới đây bỏ tiền tố `graph-nexus-` cho gọn.

## 0. Đọc repo

1. Các hệ thống cùng bộ câu hỏi/model tạo đáp án; các hệ thống retrieval dùng chung `generate()`, `ANSWER_SYSTEM`, giới hạn mặc định 500 token. Closed-book có prompt riêng, không ngữ cảnh. `threading.local()` giữ `Usage` mỗi luồng; `imap()` gộp thống kê luồng con vào luồng gọi bằng `_merge()` dưới khóa. Chi phí judge chấm điểm được tách khỏi hệ thống.
2. Header có `url`, `title`, `section`, `prev`, `next`, `links`, `symbols`; `read_page()` thêm `slug`, `markdown`. Agent dùng links/next để tìm trang tiếp; graph tạo NEXT, LINKS_TO, MENTIONS, MEMBER_OF từ metadata. `prev` được crawler dùng, không dùng trong `tool_follow_links()`.
3. Có 13 single-hop, 4 multi-hop, 3 cross-component, 2 aggregation, 1 conflict, 2 unanswerable. Dự đoán ban đầu: tìm một lần có thể thiếu mắt xích, thiếu nguồn mâu thuẫn hoặc tổng hợp không đủ; đối chiếu bằng Part 7.

## 1. Khám phá corpus

| Section | Trang | Section | Trang |
|---|---:|---|---:|
| about | 5 | basics | 8 |
| best-practices | 7 | examples | 13 |
| features | 12 | graph-nexus | 3 |
| installing | 10 | integrations | 6 |
| site | 1 | timeline-js | 24 |
| timeline-react | 21 | **Tổng** | **110** |

Dài nhất: `timeline-js-api` **41.246 ký tự**; ngắn nhất: `examples-teammessages` **105**, đo phần markdown. Có **16 cặp/32 trang gần trùng** giữa Timeline JS và React: Jaccard tập shingle 5 từ ≥0,5, chỉ so khác section; handling-time đạt 97,8%, time-zones 96,7%. Symbol theo số trang: Chart.load 12; Chart.layout 10; Chart.foreground 8; Chart.expand/setProperties/options/merge và Graph.neighbours mỗi tên 6; Chart.serialize/filter mỗi tên 5. Độ dài lệch khiến chia đoạn khó; trang gần trùng chiếm top-k và tên API xuất hiện nhiều nơi không đảm bảo lấy đúng ý. Câu cần nhiều nguồn hoặc mâu thuẫn đòi hỏi đủ bằng chứng, không chỉ đúng từ khóa.

## 2. Chunking, BM25, flat RAG

Đã làm heading_chunks, BM25.scores và RRF. Thử q01–q10, BM25 thuần, top-6 chunk; fixed size=1200/overlap=200, heading max_chars=2000. Gold chỉ chấm sau retrieval; so sánh này chưa tách ảnh hưởng kích thước khỏi chiến lược.

| Câu | Gold page rút gọn | Fixed tìm được | Heading tìm được |
|---|---|---:|---:|
| q01 | integrations-webgl | 1/1 | 1/1 |
| q04 | basics-combos; basics-layout-basics | 2/2 | 2/2 |
| q06 | features-self-links; features-graph-centrality | 2/2 | 2/2 |
| q09 | basics-map-mode; basics-combos | 1/2 | 1/2 |
| q10 | features-3d-view; basics-map-mode | 1/2 | 1/2 |

Toàn bộ 10 câu: cả hai có ít nhất một gold ở 10/10, đủ gold 8/10, recall trung bình **90%**; tạo 499 fixed/808 heading chunk. Chưa thấy heading tốt hơn fixed. Breadcrumb đưa tên trang/heading cha vào mỗi đoạn; tokenizer giữ tên API và tách camelCase/dấu chấm giúp “map mode” khớp setMapMode. RRF gộp thứ hạng, chưa dùng vì tắt embedding. Số liệu: `out/part2_experiment.json`.

## 3. Agentic loop

Judge fast kiểm đủ ngữ cảnh, JSON lỗi có fallback; answer tìm ban đầu, gộp theo id, giới hạn 14.000 ký tự, dừng khi chọn answer/hết bước/không thêm bằng chứng. Thí nghiệm API mới dùng GPT-4.1-mini/4.1:

| Câu | Bước | Hành động sau tìm ban đầu | Dừng vì |
|---|---:|---|---|
| q01 | 1 | answer | sufficient=true |
| q23, kiểm soát | 4 | follow_links → follow_links → open_page → search | hết bước, sufficient=false |
| q24 | 2 | search → search | không thêm id mới; từ chối |
| q25 | 1 | search | không thêm id mới; từ chối |

q23 dùng **một chunk ban đầu và prompt ưu tiên liên kết**, không phải hành vi mặc định hay bằng chứng câu này bắt buộc follow_links. Ba câu mặc định q01/q24/q25: agent 7 calls, flat 3, tăng 2.531/124 token vào/ra; q23 riêng tăng 4 calls và 4.937/89 token. Trace: `out/part3_live.json`, `out/part3_links_controlled_live.json`. Đã sửa slug Windows bằng `Path(path).stem` để công cụ mở trang/liên kết hoạt động.

## 4. Compiled wiki

API mới dùng Luna cho ghi chú và biên soạn: **110 trang, 16 bản sao, 22 bài wiki**; 132 calls, 202.120/51.655 token, index **0,0460 USD**, chưa tính smoke **0,0041 USD**. Các bài có nguồn hợp lệ; chưa bảo đảm mọi fact đúng. Ví dụ nguyên văn từ `data/wiki/export.md`:

> CONFLICT: The PDF export page says the PDF writer is built into Nexus and requires no additional dependencies, imports, or script tags [graph-nexus-features-pdf-export] vs the third-party libraries page says PDF export uses PDFKit and can also use SVG-to-PDFKit [graph-nexus-integrations-third-party-libraries]. The provided facts do not clarify whether those libraries are bundled internally or otherwise required by particular installations.

Đối chiếu bản gốc: PDF Export/Dependencies nói tích hợp sẵn; Third-party Libraries nói dùng PDFKit; Security còn ghi cần import PDFKit, SVG-to-PDFKit tùy chọn. **15 dòng lint chỉ là ứng viên**: có cả hai phát biểu nhất quán bị gắn CONFLICT. Hỏi thử nêu bất đồng nhưng mở đầu “Yes”; benchmark sau cho kết quả khác, phản ánh biến động model. Chi tiết: `out/part4_full_run.json`.

## 5. Knowledge graph

API mới: **110 calls**, 138.833/54.636 token, **0,0412 USD** (không gồm smoke 0,0013 USD). Graph cơ sở **1.027 node, 3.742 cạnh**:

| Loại/lớp | Số lượng |
|---|---|
| Metadata node: Page/Section/Symbol/Object | 110/11/266/11 |
| Node mới LLM: Feature/Method/Option/Event | 132/64/115/26 |
| Node mới LLM: Library/Mode/Component/Value | 40/30/83/139 |
| Deterministic: IN_SECTION/NEXT/LINKS_TO/MENTIONS/MEMBER_OF | 110/95/347/434/256; tổng 1.242 |
| LLM: CONFIGURED_BY/DEFAULT_IS/REQUIRES/PART_OF | 293/155/141/85 |
| LLM: INCOMPATIBLE_WITH/ALTERNATIVE_TO/IGNORES/REPLACED_BY | 37/30/19/15; tổng LLM 775 |
| Derived: MENTIONED_IN/RELATED | 1.089/636; tổng 1.725 |

**777 ứng viên → 775 giữ**. Sai quan hệ 1/777=0,13% (thiếu relation, đặt tên quan hệ vào head_type); sai evidence 1/777=0,13% (trích dẫn “2D 3D” quá ngắn). Một loại không hợp lệ đổi thành Feature, không loại triple. Ba triple hữu ích: map mode—REQUIRES→Leaflet và PDF export—REQUIRES→PDFKit (Security); view3d—INCOMPATIBLE_WITH→map mode (3D View). PDFKit chỉ là một phía mâu thuẫn. **Sai lọt bộ lọc:** PDF export—REQUIRES→SVG-to-PDFKit dù evidence ghi “optionally”; bộ lọc kiểm quan hệ hợp lệ và trùng văn bản, không kiểm suy diễn nghĩa. Giữ nguyên lỗi để phân tích. Audit: `out/part5_full_run.json`; hình: `out/graph.html`.

**Mở rộng SIMILAR_TO:** đã triển khai cùng loại, ≥3 trang/thực thể, Jaccard ≥0,5; thêm **137 cặp/274 cạnh**, graph mở rộng 4.016 cạnh. Tách riêng khỏi graph/benchmark cơ sở. Kiểm đọc hỗ trợ AI 20 cặp (seed=17), tiêu chí cùng nhóm chức năng, có 4/20 phù hợp: 20%, chưa phải precision do người học gán nhãn độc lập. Chạy API mới graph/hybrid trên 7 câu multi-hop/cross-component: graph giữ 71,43%, hybrid giảm 85,71%→78,57%, recall không đổi. Đây là hai lượt model khác nhau, chưa thể quy toàn bộ chênh lệch cho cạnh mới. Cạnh chỉ hỗ trợ duyệt, không coi là fact ngữ nghĩa. Xem `docs/SIMILAR_LAYER.md`; embedding là so sánh tùy chọn chưa bật.

## 6. GraphRAG

Đã làm seeds (nhãn dài + top-3 chunk), BFS hai chiều, bỏ cạnh cấu trúc/hub bậc>40 trừ seed; textualize tối đa 40 fact có nguồn + 6 đoạn từ các trang tốt nhất. `pages` tính cả nguồn fact nên có thể >6. API mới q11, Luna:

| Cách | Node/cạnh | Trang đã tới | Recall gold | Token API vào/ra |
|---|---|---:|---:|---:|
| Flat | — | — | 3/3 | 822/31 |
| Graph | 217/472 | 58 | 3/3 | 2.804/29 |
| Bỏ hub cut-off | 349/1.030 | 90 | 3/3 | 2.804/26 |
| Hybrid | 217/472 | 58 | 3/3 | 2.833/35 |

Ba gold PDF Export/Security/Third-party Libraries đều vào subgraph. Flat top-6 còn có Architecture, trang gốc Nexus và Chart Export, nhưng chunk PDF là Introduction, không phải Dependencies. Graph giữ fact từ 22 trang, có cả khẳng định tích hợp sẵn và cần PDFKit; cả bốn đáp án vẫn không nêu mâu thuẫn. Bỏ cut-off tăng node 60,8%, cạnh 118,2%, nhưng ngữ cảnh cuối giống hệt do giới hạn/xếp hạng fact; không cải thiện ở câu này. Danh sách trang và context: `out/part6_experiment.json`.

## 7. Benchmark

**150/150 cặp**, không lỗi, không cache hit; cả 6 hệ thống dùng Luna. Accuracy = trung bình điểm 0/0,5/1; calls/token/chi phí dưới đây loại judge chấm đáp án, latency từ một lượt chạy có biến động mạng. Bảng chính từ `out/benchmark.md`:

| system | accuracy | recall | latency (s) | calls/q | tokens in/out | USD/q | errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| closed_book | 32% | 0% | 2,49 | 1,0 | 51/41 | 0,000026 | 0 |
| flat | 90% | 93% | 2,17 | 1,0 | 999/45 | 0,000123 | 0 |
| agentic | 90% | 92% | 4,79 | 2,3 | 2.070/88 | 0,000251 | 0 |
| wiki | 78% | 100% | 1,67 | 1,0 | 2.273/47 | 0,000250 | 0 |
| graph | 78% | 96% | 1,99 | 1,0 | 2.752/48 | 0,000299 | 0 |
| hybrid | 78% | 98% | 2,07 | 1,0 | 2.816/47 | 0,000305 | 0 |

**Theo loại:** single-hop flat/agentic dẫn đầu 96%; aggregation agentic 100% (q07 tốt hơn flat 1/0,5); cross-component agentic 100% (q14 tốt hơn flat 1/0,5). Multi-hop flat/agentic/wiki/hybrid cùng 87,5%; conflict wiki 100% nhờ q11; unanswerable flat/wiki/graph cùng 100%, agentic/hybrid 50% vì bịa ở q25. Bảng theo loại và từng câu có trong benchmark đầy đủ.

**Recall không đủ:** wiki recall 100%, accuracy 78%; q09 có nguồn nhưng thiếu việc combos đóng/mở lại. Graph q11 recall 100% vẫn chỉ điểm 0,5 do bỏ mâu thuẫn; q03 recall 100% vẫn sai. Flat q09 recall 50% vẫn đủ ý đạt 1.

**Hòa vốn:** tổng I+N×c; N=I/(c_flat−c), chỉ khi mẫu số dương. Tính từ token gốc: c_flat=0,000122388; c_wiki=0,000250616; c_graph=0,000299124; c_hybrid=0,000304944 USD/câu. Với I_wiki=0,0460 và I_graph=0,0412, cả ba **không có N hòa vốn dương** so với flat trong workload này. Bảng chính khác nhẹ do làm tròn chi phí từng dòng.

**Đối chiếu 5 đáp án bởi trợ lý AI đọc lại nguồn/expected, không phải kiểm tra độc lập của học viên:**

| Mẫu | Judge | Đối chiếu | Nhận xét |
|---|---:|---:|---|
| flat/q01 | 1 | 1 | Đúng API WebGL |
| graph/q06 | 1 | 1 | Đúng PageRank và degree |
| wiki/q11 | 1 | 1 | Nêu đủ hai phía mâu thuẫn |
| agentic/q14 | 1 | 0,5 | Thiếu chỉ dẫn sang guide JS để xem đầy đủ |
| closed_book/q24 | 1 | 1 | Từ chối bịa giá |

Đồng ý 4/5=80%; không sửa điểm benchmark. Học viên cần tự xác nhận mẫu trước khi nộp. Judge cùng model dễ chia sẻ lỗi, thiên lệch phong cách/độ dài và chấm độ đầy đủ không nhất quán; mẫu chọn có chủ đích không đại diện 150 đáp án.

**Bootstrap ghép cặp:** lấy lại 25 id có hoàn lại 1.000 lần, seed=17; CI percentile 95% của hiệu accuracy (điểm %): agentic−flat **0 [−10; 8]**, wiki−flat **−12 [−28; 2]**, graph−flat **−12 [−22; −4]**, hybrid−flat **−12 [−24; −2]**. Hai khoảng đầu chứa 0; hai khoảng sau nghiêng về flat trong lượt này. Không điều chỉnh nhiều phép so sánh hoặc đo biến động model/judge; một câu 0→1 đổi 4 điểm %, không có ngưỡng % cố định bảo đảm ý nghĩa.

**Giới hạn/tái lập:** 25 câu, một SDK hư cấu, một lượt/cặp, judge cùng model nhỏ; giá cấu hình không đối soát hóa đơn. `python -m kb.benchmark` chạy tiếp; `--report` chỉ tạo bảng; `python -m tools.analyze_benchmark` tính hòa vốn/CI. Số liệu ở `out/part7_analysis.json`, mẫu kiểm đọc ở `out/part7_review.json`. **20 test pass**; không sửa test hoặc questions.json. Chi tiết thao tác, trace và phân tích giữ trong bản dài.

## 8. Khuyến nghị

Chọn flat BM25 làm mặc định cho corpus này: điểm 90%, chi phí thấp nhất trong các hệ thống có retrieval. Chỉ dùng agentic khi cần tìm thêm nguồn; điểm trung bình chưa tăng nhưng chi phí khoảng 2,05 lần flat và q25 vẫn bịa. Wiki hữu ích cho chủ đề/mâu thuẫn q11, graph hữu ích cho truy vết quan hệ; hiện chưa chứng minh lợi ích accuracy hay hòa vốn. Trước khi áp dụng thực tế cần câu hỏi đại diện hơn, cải thiện từ chối và đánh giá độc lập.
