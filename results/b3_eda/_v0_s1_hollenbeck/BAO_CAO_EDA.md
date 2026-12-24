# Báo cáo EDA — Bước 3 (task 12)

- Người thực hiện: Lên
- Dữ liệu: `load_split('train')` (62.534 dòng), trừ hình 1 dùng số đếm cả 3 split từ `split_strata.csv` (task 11). Không đọc test.
- Hash train: `7c77d1e0f744d984a4228710c341304214ce3afbd5f8cac2647d88af1bdc4cf7`
- Thư viện: Python 3.12.10, pandas 2.3.3, scikit-learn 1.6.1, matplotlib 3.11.2
- Nguồn số: `notebooks/03_eda.ipynb` → `06_Results/b3_eda/eda_summary.json`. File này do `src/eda/eda.py::build_report` sinh ra, không sửa tay.
- Tầng nhãn: Thật, Giả (S1); AI = S2-CG, Người S2-OR. Hình nào so Tầng 1 cũng đặt AI cạnh OR (cùng nguồn) để tách nội dung khỏi nguồn.

## Phân tích 9 hình

### eda_01_label_distribution
- Câu hỏi: Các tầng nhãn phân bố thế nào theo nguồn và theo split?
- Số: train/val/test = 62.534 / 13.402 / 13.401 (70,0% / 15,0% / 15,0%). Train: Thật (S1) 9.135 (14,6%); Giả (S1) 25.140 (40,2%); AI (S2-CG) 14.109 (22,6%); Người (S2-OR) 14.150 (22,6%). S1 34.275, S2 28.259 dòng. Thật/Giả = 0,36.
- Nhận định nghiệp vụ: Mọi tầng giữ đúng 70/15/15 nên số đo trên val đại diện được cho test. Tầng 2 lệch lớp (Giả gấp 2,8 lần Thật): mô hình đoán toàn 'Giả' đã đạt Accuracy 73,3%, nên Accuracy không phản ánh khả năng bắt review Thật (tức là khả năng không tố oan).
- Hành động: Tầng 2 báo Macro-F1, Balanced Accuracy và FPR tố oan thay cho Accuracy (harness task 13). Không cân bằng lại split; nếu cần thì dùng class weight trong train.
- Nguồn số: `06_Results/b3_eda/split_strata.csv` → `eda_summary.json` › `eda_01` (`eda_01_label_distribution.png`).

### eda_02_text_length
- Câu hỏi: Độ dài review khác nhau thế nào giữa các tầng, và `max_length` nên đặt bao nhiêu?
- Số: Số từ (median / p95 / max): Thật (S1) 29 / 135 / 921; Giả (S1) 46 / 136 / 2.382; AI (S2-CG) 35 / 211 / 318; Người (S2-OR) 43 / 261 / 373. Dài hơn 256 từ: 2,0% train, dài hơn 512 từ: 0,04%.
- Nhận định nghiệp vụ: Trong S1, review Giả dài hơn Thật (median 46 so với 29 từ). Độ dài là tín hiệu Tầng 2 nhưng cũng là lối tắt dễ học: review thật ngắn kiểu 'great product' sẽ bị đẩy về Thật bất kể nội dung. Ở S2, AI và OR có median gần nhau (35 vs 43) nhưng AI bị chặn trần 318 từ.
- Hành động: Không cắt tay văn bản. `max_length` 256 token phủ khoảng 98% review (số từ ≤ 256; token thường nhiều hơn từ nên cần kiểm lại bằng tokenizer). Phân tích lỗi Tầng 2 phải tách theo nhóm độ dài.
- Nguồn số: `eda_summary.json` › `eda_02` (`eda_02_text_length.png`).

### eda_03_rating
- Câu hỏi: Rating khác nhau giữa các tầng không, có dùng làm đặc trưng được không?
- Số: Tỷ lệ 5 sao: Thật (S1) 100,0%; Giả (S1) 100,0%; AI (S2-CG) 61,1%; Người (S2-OR) 60,8%. S1 chỉ có review 5 sao: có. S2 dưới 5 sao: 39,1%. Lệch tỷ lệ từng mức sao giữa AI và OR tối đa 0,72%.
- Nhận định nghiệp vụ: Luật nhãn S1 (task 10, `NGUON.md`) chỉ lấy review 5 sao ở cả hai lớp để số sao không thành lối tắt Thật/Giả. Hệ quả: mọi review dưới 5 sao đều là S2. Trong S2, AI và OR có phân bố sao gần như trùng. Rating vì thế chỉ còn là mã nguồn.
- Hành động: Cấm rating ở Tầng 1 (lối tắt nguồn). Không dùng ở Tầng 2 (hằng số). Chỉ dùng làm chiều phân tích trên BI. Ghi giới hạn: hệ thống chưa được kiểm trên review dưới 5 sao của người thật.
- Nguồn số: `eda_summary.json` › `eda_03` (`eda_03_rating.png`).

### eda_04_missing_by_source
- Câu hỏi (thay cho 'VP × nhãn' của plan, vì VP trống toàn bộ): Tỷ lệ thiếu của các cột metadata phụ thuộc vào nguồn hay vào nhãn?
- Số: VP trống ở cả hai nguồn: có. Cột chỉ một nguồn có: `category_raw`, `review_title`, `product_id`, `product_title`, `review_date`, `n_helpful`, `n_photos`. Lệch tỷ lệ thiếu giữa AI và OR tối đa 0,00%. Giữa Thật và Giả lệch lớn nhất ở `product_title` (27,2% vs 14,1%).
- Nhận định nghiệp vụ: Thiếu dữ liệu chủ yếu là thiếu có cấu trúc theo nguồn: mọi đặc trưng 'thiếu X' là cờ nguồn, dùng cho Tầng 1 là học S1/S2 thay vì AI/Người (khớp s_leak AUC 0,97–1,0). Trong S1, `product_title` thiếu theo sản phẩm (cột mức sản phẩm), mà sản phẩm gắn với nhãn, nên cờ thiếu cột này cũng lộ nhãn qua sản phẩm.
- Hành động: Tầng 1 chỉ dùng văn bản. Tầng 2 chạy hai bản (chỉ văn bản; văn bản + metadata S1), bản metadata không dùng cờ thiếu `product_title`. Baseline 'VP = N thì Giả' không thực hiện được, báo task 14.
- Nguồn số: `eda_summary.json` › `eda_04` (`eda_04_missing_by_source.png`).

### eda_05_category
- Câu hỏi: Danh mục sản phẩm phân bố thế nào theo nguồn, có gây rò rỉ không?
- Số: S1 trống category 100%. S2 có 10 danh mục (lớn nhất `Kindle_Store_5`), AI chiếm 49,9% S2; lệch tỷ lệ một danh mục giữa AI và OR tối đa 0,38%.
- Nhận định nghiệp vụ: Có category hay không chính là S1 hay S2, nên category rò nguồn hoàn toàn. Trong S2, AI và OR chia đều mọi danh mục, nên category không giúp phân biệt AI với người viết. Đây là lý do plan đưa S2-OR vào lớp Người.
- Hành động: Cấm category ở Tầng 1. Báo cáo kết quả Tầng 1 tách riêng trên S2 (AI vs OR) để chứng minh mô hình không dựa vào nguồn.
- Nguồn số: `eda_summary.json` › `eda_05` (`eda_05_category.png`).

### eda_06_format
- Câu hỏi: Dấu câu cuối và các đặc điểm định dạng khác nhau thế nào giữa các tầng?
- Số: kết thúc bằng . ! ?: Thật (S1) 75,7% / Giả (S1) 80,6% / AI (S2-CG) 34,9% / Người (S2-OR) 89,7%; có 2 khoảng trắng liền: Thật (S1) 87,9% / Giả (S1) 56,2% / AI (S2-CG) 45,4% / Người (S2-OR) 37,3%; có xuống dòng: Thật (S1) 0,0% / Giả (S1) 0,0% / AI (S2-CG) 16,8% / Người (S2-OR) 20,5%; có nháy cong ‘ ’ “ ”: Thật (S1) 15,2% / Giả (S1) 21,0% / AI (S2-CG) 0,0% / Người (S2-OR) 0,0%; có HTML entity: Thật (S1) 0,0% / Giả (S1) 0,0% / AI (S2-CG) 0,2% / Người (S2-OR) 0,7%.
- Nhận định nghiệp vụ: Có hai loại tín hiệu. (1) Trong cùng S2, AI kết thúc bằng dấu câu ít hơn hẳn OR (35% vs 90%) nhiều khả năng vì GPT-2 bị cắt giữa câu khi sinh: đúng với dữ liệu này nhưng không tổng quát cho LLM hiện đại. (2) Xuống dòng và HTML entity chỉ S2 có, nháy cong chỉ S1 có, hai khoảng trắng lệch giữa Thật và Giả (88% vs 56%): đây là dấu vết thu thập.
- Hành động: Chuẩn hoá trong `serve/preprocess.py` (gộp khoảng trắng, xuống dòng thành khoảng trắng, giải mã HTML entity, nháy cong thành nháy thẳng). Tầng 1 báo thêm bản bỏ dấu câu cuối.
- Nguồn số: `eda_summary.json` › `eda_06` (`eda_06_format.png`); đối chiếu `s_leak.csv` (task 10).

### eda_07_reviews_per_product
- Câu hỏi: Mỗi sản phẩm (S1) và mỗi nhóm (S2) có bao nhiêu review, và nhãn có gắn với sản phẩm không?
- Số: S1 train có 1.898 sản phẩm (984 Thật, 914 Giả); 0 sản phẩm có cả hai nhãn. Review/sản phẩm: median 6 (Thật 4, Giả 12), p90 41, max 526; 15,7% sản phẩm chỉ có 1 review; top 1% (19 sản phẩm) chiếm 16,0% review S1. S2: 27.718 nhóm, 99,0% nhóm 1 review, lớn nhất 28.
- Nhận định nghiệp vụ: Nhãn S1 gắn theo sản phẩm: biết sản phẩm là biết nhãn. Sản phẩm Giả cũng đông review hơn (median 12 so với 4), nên 'số review của sản phẩm' tự nó đã là đặc trưng lộ nhãn. Một số ít sản phẩm lớn chiếm phần đáng kể dữ liệu, nên CI tính theo review sẽ hẹp giả tạo. S2 gần như toàn nhóm 1 review, chỉ vài cụm gần trùng.
- Hành động: Giữ chia tập theo `group_id` (task 11). Bootstrap CI theo `group_id` (harness task 13). Đặc trưng theo sản phẩm (target encoding, đếm review/sản phẩm) chỉ tính trên OOF. Phân tích lỗi báo thêm Macro-F1 trung bình theo sản phẩm.
- Nguồn số: `eda_summary.json` › `eda_07` (`eda_07_reviews_per_product.png`).

### eda_08_top_ngrams
- Câu hỏi: Những từ và cụm từ nào phân biệt review Thật với Giả, khi đã loại ảnh hưởng của sản phẩm?
- Số: Tính ở mức sản phẩm (mỗi sản phẩm nặng như nhau), chỉ xét 1.078 n-gram có mặt ở ≥ 20 sản phẩm mỗi lớp, bỏ stopword. Ngưỡng Bonferroni (α = 0,05, hai phía) là |z| ≥ 4,07: 66 n-gram nghiêng Giả vượt ngưỡng, 0 n-gram nghiêng Thật vượt ngưỡng (mạnh nhất |z| = 3,72). Nghiêng về Giả: `really`, `easy`, `use`, `good`, `like`, `time`, `quality`, `comes`. Nghiêng về Thật (chưa vượt ngưỡng): `service`, `christmas`, `customer service`, `months`, `customer`, `great product`, `grandson`, `advertised`. Kiểm lại trên review cùng khoảng 20–60 từ (17.173 review, median Giả 39 / Thật 35 từ; ngưỡng |z| ≥ 3,86): vượt ngưỡng phía Giả 15 n-gram (`easy`, `good`, `really`, `quality`, `useful`, `material`, `easy use`, `good quality`); phía Thật 1 (`purchased`). Bảng đủ: `eda_08_ngram_contrast.csv`, `eda_08_ngram_contrast_cung_do_dai.csv`.
- Nhận định nghiệp vụ: Phía Giả có tín hiệu rõ và vẫn còn khi đã khớp độ dài: review Giả dùng nhiều từ mô tả tính năng, chất lượng sản phẩm (easy, quality, easy use, material, comes), phù hợp (giả thuyết, chưa kiểm) với việc review được viết theo yêu cầu của người bán. Phía Thật yếu: trên toàn bộ không n-gram nào vượt ngưỡng, và nhiều từ đứng đầu chỉ là khen chung (great product, works great). Khi khớp độ dài, phía Thật nổi lên các từ về thời gian dùng và việc mua (months, years, ago, purchased) nhưng z gần ngưỡng, chỉ nên coi là gợi ý. Chênh lệch trên toàn bộ một phần do độ dài (median Giả 46 từ, Thật 29 từ).
- Hành động: Đặc trưng n-gram/TF-IDF chỉ fit trong fold (OOF). Đưa 'tỷ lệ từ mô tả tính năng' và 'nhắc tới thời gian dùng' vào danh sách ứng viên làm giàu (Bước 5), phải qua kiểm định trước khi dùng. Khi so mô hình Tầng 2, báo thêm kết quả trên tập con cùng khoảng độ dài.
- Nguồn số: `eda_summary.json` › `eda_08`, `eda_08_ngram_contrast.csv` (`eda_08_top_ngrams.png`).

### eda_09_date_by_label (thêm ngoài danh sách plan)
- Câu hỏi: Ngày đăng của S1 có gắn với nhãn Thật/Giả không?
- Số: S1 có ngày trong các năm 2019, 2020. Tỷ lệ Thật theo quý từ 14,4% (2020Q4, 216 review) đến 99,8% (2019Q3, 633 review). AUC của riêng quý đăng khi đoán `y_t2` (task 10, toàn bộ dữ liệu trước khi chia): 0,70.
- Nhận định nghiệp vụ: Plan 3.5 giả định không có ngày đăng; thực tế S1 có. Tỷ lệ Thật đổi mạnh theo quý vì luật nhãn: lớp Giả chỉ tính review từ ngày bắt đầu chiến dịch thuê review (sớm nhất 10/2019, `NGUON.md`), nên quý đầu gần như toàn Thật. Mô hình dùng ngày sẽ học luật gán nhãn thay vì cách review được viết.
- Hành động: Không dùng ngày thô ở Tầng 2. Không chia theo thời gian (S2 không có ngày). Ghi rủi ro rò rỉ thời gian ở Bước 8.
- Nguồn số: `eda_summary.json` › `eda_09` (`eda_09_date_by_label.png`).

## Bảng tiền xử lý (phát hiện – hành động – lý do)

| Phát hiện | Hành động | Lý do |
|---|---|---|
| VP trống 100% ở cả S1 và S2 (hình 4) | Bỏ VP khỏi mọi mô hình. Baseline quy tắc hiện trạng 'VP = N thì Giả' (plan mục 6) không chạy được, task 14 cần quy tắc khác | Không có dữ liệu, không phải lỗi xử lý |
| S1 có 100% review 5 sao; S2 có 39,1% dưới 5 sao (hình 3) | Cấm rating ở Tầng 1; ở Tầng 2 rating là hằng số nên không dùng | rating < 5 đồng nghĩa với S2 -> lối tắt nguồn cho Tầng 1 |
| category chỉ S2 có (S1 trống 100%); trong S2 AI và OR chia đều mọi danh mục (lệch tối đa 0,38%) (hình 5) | Cấm category ở Tầng 1; không có ở Tầng 2 | Danh mục chỉ mã hoá nguồn, không mang tín hiệu AI/Người trong cùng nguồn |
| review_title, product_title, review_date, n_helpful, n_photos chỉ S1 có (hình 4) | Cấm ở Tầng 1, kể cả cờ 'thiếu X'. Tầng 2 chỉ dùng ở bản 'văn bản + metadata' | Thiếu có cấu trúc theo nguồn, s_leak AUC 0,97–1,0 khi đoán nguồn |
| Hai khoảng trắng liền: Thật 88% vs Giả 56% (hình 6) | Gộp khoảng trắng về 1 trong serve/preprocess.py, áp dụng như nhau cho train, đánh giá, demo | Dấu vết định dạng khi thu thập, không phải nội dung |
| Xuống dòng và HTML entity chỉ có ở S2 (S1: 0% xuống dòng); nháy cong chỉ có ở S1 (S2: 0%) (hình 6) | Đổi xuống dòng thành khoảng trắng, giải mã HTML entity, đổi nháy cong thành nháy thẳng | Ba đặc điểm này chỉ mã hoá nguồn |
| Kết thúc bằng dấu câu: AI 35% vs OR 90% (cùng nguồn S2) (hình 6) | Giữ trong văn bản nhưng Tầng 1 phải báo thêm bản bỏ dấu câu cuối (ablation) | Nhiều khả năng do GPT-2 bị cắt giữa câu; tín hiệu thật trong dữ liệu nhưng không tổng quát cho LLM hiện đại |
| Độ dài: 2,0% review train dài hơn 256 từ (hình 2) | Không cắt tay văn bản; chọn max_length khi huấn luyện dựa trên tỷ lệ này | Giữ nguyên dữ liệu, quyết định cắt thuộc mô hình |
| Sản phẩm S1 thuần một nhãn (0/1898 sản phẩm có cả hai nhãn); top 1% sản phẩm chiếm 16,0% review S1 (hình 7) | Đã chia theo nhóm (task 11). Bootstrap CI theo group_id; đặc trưng theo sản phẩm chỉ tính trên OOF | Biết sản phẩm là biết nhãn -> rò rỉ thực thể |
| Ngày đăng S1 gắn với nhãn: tỷ lệ Thật theo quý từ 14,4% đến 99,8% (hình 9) | Không dùng ngày thô ở Tầng 2; không chia tập theo thời gian | Lối tắt thời điểm thu thập, không tổng quát khi triển khai |

Bảng đủ: `tien_xu_ly.csv`. Từ điển dữ liệu: `tu_dien_du_lieu.csv`.
