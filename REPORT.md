# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên** Nguyễn Hoàng Ân · **MSSV** 2A202604025  
**Môi trường kiểm tra** WSL, Python 3.11, `LLM_PROVIDER=stub`  
**Model benchmark ban đầu** GPT‑5.4 (`gpt-5.4-2026-03-05`) và GPT‑5.4 mini (`gpt-5.4-mini-2026-03-17`)

## 0. Đọc repo (mục 0.1)

**Kiểm tra môi trường.** WSL đọc đủ 110 trang và 25 câu hỏi. Bộ test offline cho kết quả **20 passed**, gồm kiểm tra các trang chuẩn khớp với slug của corpus.

1. **So sánh và tính token.** Sáu hệ thống dùng cùng 25 câu và cùng model trả lời. `run_one()` đặt lại bộ đếm mỗi lượt và ghi token, thời gian trước khi gọi judge. Với `imap()`, `_merge()` cộng `Usage` của từng worker vào bộ đếm của luồng gọi.

2. **Cấu trúc trang.** Metadata gồm `url`, `title`, `section`, `prev`, `next`, `links` và `symbols`. Loader thêm `slug` và `markdown`. `prev/next` mô tả thứ tự tài liệu, `next` tạo cạnh `NEXT`, `links` phục vụ `follow_links` và cạnh `LINKS_TO`, còn `symbols` tạo cạnh `MENTIONS`.

3. **Nhóm câu và dự đoán.** 13 `single_hop`, 4 `multi_hop`, 3 `cross_component`, 1 `conflict`, 2 `aggregation` và 2 `unanswerable`. Tôi dự đoán Flat RAG dễ bỏ sót một phần bằng chứng khi câu hỏi cần nhiều trang, nhất là ở `multi_hop`, `cross_component` và `conflict`.

## 1. Khám phá corpus

| Section | Số trang |
|---|---:|
| `timeline-js` | 24 |
| `timeline-react` | 21 |
| `examples` | 13 |
| `features` | 12 |
| `installing` | 10 |
| `basics` | 8 |
| `best-practices` | 7 |
| `integrations` | 6 |
| `about` | 5 |
| `graph-nexus` | 3 |
| `site` | 1 |
| **Tổng** | **110** |

- **Độ dài nội dung Markdown.** Trang dài nhất là `graph-nexus-timeline-js-api` (41.246 ký tự). Trang ngắn nhất là `examples-teammessages` (105 ký tự).
- **Symbol phổ biến.** `Chart.load` có mặt trên 12 trang, `Chart.layout` trên 10 trang và `Chart.foreground` trên 8 trang. Mỗi symbol được tính một lần trên mỗi trang.
- **Trang gần trùng.** So Jaccard trên tập cụm 5 từ viết thường, có **16/5.243 cặp khác section** đạt ngưỡng 0,5. Cả 16 cặp đều giữa `timeline-js` và `timeline-react`. Cặp `handling-time` có điểm cao nhất (0,978).

**Nhận xét.** Hai nhóm Timeline chiếm 45/110 trang, nên các đoạn giống nhau dễ khiến retriever nhầm phiên bản JS với React. Cặp `getting-started` chỉ đạt 0,245 ở cấp trang nhưng có phần mở đầu tương tự. Các symbol phổ biến như `Chart.load` giúp tìm trang ứng viên, còn ngữ cảnh giúp chọn đúng hướng dẫn.

## 2. Chunking, BM25, flat RAG

Hai chiến lược dùng cùng BM25, tắt embedding. Bảng đếm số trang nguồn chuẩn phân biệt tìm được trong top 6 chunk.

| Câu hỏi | Gold page | `fixed` top-6 có gold? | `heading` top-6 có gold? |
|---|---|---|---|
| q01 · `single_hop` | `graph-nexus-integrations-webgl` | Có (1/1) | Có (1/1) |
| q02 · `single_hop` | `graph-nexus-integrations-webgl` | Có (1/1) | Có (1/1) |
| q06 · `multi_hop` | `graph-nexus-features-graph-centrality`, `graph-nexus-features-self-links` | Có (2/2) | Có (2/2) |
| q09 · `cross_component` | `graph-nexus-basics-combos`, `graph-nexus-basics-map-mode` | Có (1/2) | Có (1/2) |
| q11 · `conflict` | `graph-nexus-about-security`, `graph-nexus-features-pdf-export`, `graph-nexus-integrations-third-party-libraries` | Có (2/3) | Có (3/3) |

**Kết quả.** Cả hai tìm được ít nhất một trang chuẩn ở **5/5 câu**. `fixed` tìm đủ ở **3/5**, còn `heading` đạt **4/5**. Tổng độ phủ lần lượt là **7/9** và **8/9** cặp câu–trang chuẩn. Ở q11, trang PDF Export tăng từ hạng 7 lên hạng 6 với `heading`. Ở q09, cả hai đều bỏ sót trang Combos.

**Tín hiệu cho BM25.** Breadcrumb đưa tên trang và mục vào chunk, như `WebGL > How to check if your environment supports WebGL` ở q01. Tokenizer giữ tên đầy đủ dạng chữ thường của `GraphNexus.webGLSupport()` và tách thêm `web`, `gl`, `support` để khớp cả tên API lẫn các từ trong câu hỏi.

## 3. Agentic loop

Agentic và Flat dùng cùng câu hỏi và BM25. `steps` đếm lượt judge sau lần tìm ban đầu.

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---:|---|---|
| q01 · Hỗ trợ WebGL | 1 | Tìm ban đầu → `answer` | Judge thấy đủ bằng chứng. Câu trả lời nêu đúng `GraphNexus.webGLSupport()`. |
| q11-variant · Đối chiếu tài liệu PDFKit | 2 | Tìm ban đầu → `follow_links` từ Platforms and Dependencies → `answer` | Judge báo đủ khi đã có danh sách liên kết. Nội dung trang PDF Export chưa được đọc. |
| q24 · Giá giấy phép theo developer | 2 | Tìm ban đầu → `search` (thêm 1 chunk) → `search` (thêm 0 chunk) | Lượt tìm cuối không có bằng chứng mới. Model trả lời “The documentation does not cover this.” |

| Câu | Lượt gọi LLM Agentic / Flat | Token vào Agentic / Flat | Token ra Agentic / Flat |
|---|---:|---:|---:|
| q01 | 2 / 1 (+1) | 895 / 549 (+346) | 103 / 38 (+65) |
| q11-variant | 3 / 1 (+2) | 3.606 / 1.739 (+1.867) | 254 / 157 (+97) |
| q24 | 3 / 1 (+2) | 2.519 / 905 (+1.614) | 99 / 10 (+89) |

**Phân tích.** BM25 và xem liên kết chạy cục bộ. Mỗi lượt judge thêm một lần gọi LLM ngoài lượt sinh câu trả lời.

**Giới hạn của q11-variant.** Đây là câu chẩn đoán ngoài bộ 25 câu, có nhắc đối chiếu hướng dẫn được liên kết. `follow_links` tìm được link đến PDF Export nhưng judge dừng trước khi mở trang. Flat cũng bỏ sót trang này và dùng Upgrading để kết luận các nguồn đồng ý. Mâu thuẫn cụ thể được đối chiếu ở Mục 4.

## 4. Compiled wiki

- **Kết quả build.** Bản đầu có 18/21 bài thiếu mục *Conflicts and caveats* do giới hạn 1.024 token. Tăng giới hạn và kiểm tra cấu trúc đã xử lý lỗi cắt bài. Thử lại JSON lỗi và làm mới ghi chú rỗng đã khôi phục chủ đề Map Mode. Bản mới có **22/22 bài đủ mục bắt buộc**, 16 trang gần trùng và 20 cảnh báo lint cần đối chiếu.
- **Dòng lint đã kiểm chứng** (chủ đề `dependencies-security`).

  > CONFLICT: PDF export uses PDFKit and can also use SVG-to-PDFKit [graph-nexus-integrations-third-party-libraries] vs PDF export has no dependencies and nothing extra to install, import, or load [graph-nexus-features-pdf-export].

- **Đối chiếu và trả lời.** Mục *Dependencies* của trang PDF Export ghi trình ghi PDF đã tích hợp sẵn. Trang Platforms and Dependencies ghi PDF export dùng PDFKit. Câu trả lời Wiki ở q11 nêu rõ tài liệu mâu thuẫn và dẫn cả hai nguồn, đạt **1/1**.
- **Chi phí index** (`out/index_costs.json`). Bản đo có **132 lượt**: 110 lượt trích lại ghi chú bằng model ID mới và 22 lượt biên dịch. Tổng **196.808 token vào**, **68.003 token ra**, chi phí ước tính **0,9969 USD**, gồm cả lượt dùng cache.

## 5. Knowledge graph

Đồ thị 110 trang có **1.011 nút, 3.774 cạnh**. Bản vẽ `map mode` trong `out/graph.html` có **257 nút, 840 cạnh**.

| Lớp | Nút bổ sung theo loại | Cạnh theo quan hệ |
|---|---|---|
| Deterministic | **398** · Symbol 266, Page 110, Section 11, Object 11 | **1.242** · MENTIONS 434, LINKS_TO 347, MEMBER_OF 256, IN_SECTION 110, NEXT 95 |
| LLM | **613** · Feature 153, Value 145, Option 121, Method 53, Library 52, Component 48, Event 28, Mode 13 | **833** · CONFIGURED_BY 225, PART_OF 185, REQUIRES 172, DEFAULT_IS 123, ALTERNATIVE_TO 60, INCOMPATIBLE_WITH 29, REPLACED_BY 22, IGNORES 17 |
| Derived | **0** | **1.699** · MENTIONED_IN 1.079, RELATED 620 |

**Bộ lọc và chi phí.** Giữ **833/838 triple (99,40%)**. Loại **5/838 (0,60%)** vì loại quan hệ ngoài ontology. Không có triple bị loại vì sai kiểu thực thể hoặc evidence. 110 lượt gọi dùng 138.321 token vào và 58.108 token ra, chi phí index ước tính **1,2174 USD**.

**Ba triple hữu ích đã đối chiếu với nguồn**

- `map mode → REQUIRES → Leaflet.js`. Cần tải Leaflet.js trước khi hiện bản đồ [graph-nexus-basics-map-mode].
- `self links → CONFIGURED_BY → selfLinks`. Tuỳ chọn bật self links [graph-nexus-features-self-links].
- `3D view → CONFIGURED_BY → view3d`. Tuỳ chọn bật 3D [graph-nexus-features-3d-view].

**Triple sai lọt qua.** `PDF export → REQUIRES → SVG-to-PDFKit` dùng đoạn trích có thật, nhưng nguồn ghi thư viện này là **tùy chọn**. Đoạn trích khớp trang vẫn có thể bị diễn giải sai quan hệ [graph-nexus-about-security].

## 6. GraphRAG

**q11 · Mâu thuẫn PDFKit.** Với 2 hop và ngưỡng hub 40, GraphRAG duyệt **185 nút, 407 cạnh, 52 trang**. Cả ba trang chuẩn (Security, PDF Export và Platforms and Dependencies) xuất hiện trong subgraph, ngữ cảnh cuối và top 6 chunk của Flat.

**Bằng chứng bị bỏ sót.** GraphRAG lấy `PDF Export > Introduction`. Phát biểu về trình ghi tích hợp nằm ở mục **Dependencies** và vắng mặt trong ngữ cảnh, còn các cạnh từ Security và Platforms and Dependencies đưa vào phía nói cần PDFKit.

**Tắt hub cut-off.** Cùng 2 hop, đồ thị mở rộng lên **326 nút, 932 cạnh, 92 trang**. Ngữ cảnh cuối giống hệt bản có chặn hub.

**Kết quả với model thật.** Flat, GraphRAG và Hybrid đều có **3/3 trang chuẩn** nhưng trả lời “Yes”, bỏ sót phía nói trình ghi PDF đã tích hợp. Token ngữ cảnh lần lượt là **876**, **2.558** và **2.726** (ước tính).

## 7. Benchmark

Benchmark có **150 lượt, 0 lỗi**. Chỉ 25 lượt Wiki được đo lại. Cache xác nhận lần này dùng ID `openai/gpt-5.4-20260305` để trả lời, khác ID ghi ở lần đầu. So sánh trước–sau vì thế mang tính mô tả. Giá theo triệu token vào/ra là 2,50/15,00 USD cho strong và 0,75/4,50 USD cho fast. Chi phí trả lời loại trừ judge. [Bảng điểm đầy đủ](out/benchmark.md)

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 44% | 0% | 3.19 | 1.0 | 51 / 87 | 0.0014 | 0 |
| flat | 92% | 93% | 2.39 | 1.0 | 999 / 94 | 0.0039 | 0 |
| agentic | 94% | 92% | 4.14 | 2.1 | 1634 / 116 | 0.0039 | 0 |
| wiki | 70% | 98% | 2.45 | 1.0 | 3097 / 88 | 0.0091 | 0 |
| graph | 88% | 93% | 2.20 | 1.0 | 2771 / 84 | 0.0082 | 0 |
| hybrid | 90% | 100% | 2.38 | 1.0 | 2883 / 94 | 0.0086 | 0 |

**Theo nhóm câu hỏi**

- **Single-hop (13 câu).** Agentic và Graph dẫn đầu (96%). Wiki tăng từ 62% lên 73%. Ở q08, bài Map Mode khôi phục thông tin Leaflet 1.3.4, giúp điểm và recall từ 0 lên 1.
- **Multi-hop (4 câu).** Flat và Agentic đạt 100%. Wiki còn 75% vì từ chối q06 về self links dù tìm đủ trang chuẩn.
- **Cross-component (3 câu).** Flat, Agentic và Hybrid đạt 100%. Wiki tăng từ 0% lên 17% nhờ q14 đạt 0,5. q09 có đủ trang chuẩn nhưng Wiki Map Mode thiếu hành vi đóng/mở combo. q10 chỉ tìm 1/2 trang chuẩn và từ chối. Chi tiết Map Mode bỏ qua `view3d` có trong ghi chú 3D View cũ nhưng mất ở lần trích lại.
- **Aggregation (2 câu).** Cả năm hệ thống có truy xuất đạt 75%. Ở q07, Flat được 0,5 vì bỏ sót việc betweenness xét hướng của link.
- **Conflict (1 câu).** Wiki là hệ thống duy nhất đạt 1 điểm ở q11 vì trình bày cả hai phát biểu về PDFKit.
- **Unanswerable (2 câu).** Năm hệ thống có truy xuất đạt 100%. q24 và q25 không có trang chuẩn nên recall là `None` và bị loại khỏi trung bình recall.

**Recall và accuracy.** Hybrid đạt 100% recall và 90% accuracy. Ở q11, Flat và Hybrid tìm đủ trang chuẩn nhưng chỉ đạt 0,5. Ở q12, Wiki có recall 1,0 nhưng đạt 0 điểm. Chi tiết Helvetica có trong trang PDF Export đã mất từ bước trích ghi chú.

**Hòa vốn so với Flat.** Số câu hòa vốn bằng chi phí index chia cho mức tiết kiệm mỗi câu nếu mức đó dương. Wiki và Graph tốn **0,0091** và **0,0082 USD/câu**, cao hơn Flat (**0,0039**), nên không hòa vốn khi cộng thêm chi phí index.

**Độ trễ Wiki.** Bản trước có q25 mất 363,04 giây. Lần mới q25 mất 1,53 giây, trung bình Wiki là 2,45 giây và trung vị 2,48 giây. Chênh lệch giữa hai lần đo chịu ảnh hưởng của lượt bất thường cũ.

**Đối chiếu tay 5 câu.** Chấm theo đáp án chuẩn và kiểm tra các nhận định bổ sung trên trang gốc. Kết quả trùng judge **3/5** trên mẫu kiểm tra có chủ đích.

| Lượt kiểm tra | Tay / Judge | Căn cứ |
|---|---:|---|
| Flat · q02 | 1 / 0,5 | Đúng lệnh và thời điểm gọi. WebGL mặc định từ 3.5 và chế độ `auto` đều xuất hiện trong tài liệu WebGL và Performance. |
| Wiki · q11 | 1 / 1 | Nêu được cả trình ghi tích hợp lẫn phía nói dùng PDFKit. |
| Graph · q14 | 0 / 0 | Từ chối dù hướng dẫn React xác nhận các thay đổi giống bản JS. |
| Agentic · q19 | 1 / 0,5 | Trang Upgrading ghi namespace cũ là `Nexus`. Tài liệu TypeScript cũng có ví dụ named import. |
| Flat · q25 | 1 / 1 | Từ chối đúng khi bộ tài liệu thiếu hướng dẫn Svelte. |

Judge dùng cùng model với generator nên có thể ưu tiên cách diễn đạt quen thuộc. Hai bất đồng minh họa việc judge trừ điểm cho chi tiết có căn cứ mà đáp án chuẩn không liệt kê.

**Bootstrap và giới hạn.** Lấy mẫu 25 ID có hoàn lại theo cặp, lặp 1.000 lần với seed 17. So với Flat, Agentic **+2 [−4, +8]**, Graph **−4 [−16, +6]** và Hybrid **−2 [−10, +6]** điểm phần trăm (KTC 95%). Các khoảng đều chứa 0. Mẫu có 25 câu, nhóm conflict chỉ có một câu. Độ trễ lấy giá trị lớn hơn giữa thời gian đo thực tế và thời gian LLM trong cache.

## 8. Khuyến nghị

Với bộ tài liệu SDK tương tự, tôi sẽ chọn Flat RAG theo heading làm mặc định vì đạt 92%, với một lượt gọi LLM và độ trễ trung bình 2,39 giây. Tôi sẽ thử Agentic khi lần truy xuất đầu cho thấy thiếu bằng chứng, vì mức tăng quan sát được là 2 điểm phần trăm, lên 94%, còn độ trễ lên 4,14 giây. Wiki đạt 70% sau khi khôi phục Map Mode và xử lý đúng q11, nên tôi sẽ thử thêm trên các chủ đề có tài liệu mâu thuẫn. Với Graph và Hybrid, tôi sẽ đo độ phủ ở cấp đoạn trước khi đầu tư thêm.
