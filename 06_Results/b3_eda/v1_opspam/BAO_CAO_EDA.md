# Báo cáo EDA v1-opspam: Bước 3 (task 12)

- Người thực hiện: Lên
- Dữ liệu: train v1-opspam (29.218 dòng; S1 959 dòng, 12 khách sạn). Hình phân bố nhãn dùng số đếm 3 split từ `split_strata.csv` (task 11). Không đọc test.
- Hash train: `6211af39f0e0df82083f68430678705a9f1fb92b445a073502f85e78495b620b`
- Thư viện: Python 3.12.10, pandas 2.3.3, scikit-learn 1.6.1, matplotlib 3.11.2, nltk 3.10.3 (VADER)
- File do `src/eda/eda_v1.py::build_report` sinh ra, không sửa tay.

## Phân tích 9 hình

### eda_01_label_distribution
- Câu hỏi: Nhãn phân bố thế nào theo split và nguồn?
- Số: train/val/test = 29.218 / 6.376 / 6.374. S1 theo split: 959 / 319 / 318 dòng (12 / 4 / 4 khách sạn). S1 chỉ chiếm 3,3% train. Train: Thật (S1) 479; Giả (S1) 480; AI (S2-CG) 14.109; Người (S2-OR) 14.150.
- Nhận định nghiệp vụ: Tầng 2 cân bằng Thật/Giả nên Accuracy dùng được, nhưng val/test S1 chỉ khoảng 320 dòng: CI rộng, chênh vài điểm giữa hai mô hình có thể không có ý nghĩa. Trong tập 3 lớp, S2 lấn át S1 về số lượng.
- Hành động: Harness (task 13) báo CI bootstrap theo khách sạn cho Tầng 2; Macro-F1 3 lớp báo kèm số theo từng nguồn.
- Nguồn số: `eda_summary.json` › `eda_01` (`eda_01_label_distribution.png`).

### eda_02_length_s1
- Câu hỏi: Độ dài review S1 khác nhau thế nào theo nhãn và cực tính?
- Số: median số từ: Thật pos 106; Giả pos 104; Thật neg 161; Giả neg 162. AUC của riêng độ dài khi đoán Thật/Giả: 0,51 (Thật dài hơn).
- Nhận định nghiệp vụ: Độ dài gần như không phân biệt Thật/Giả trong OpSpam (khác S1 Hollenbeck cũ). Ott 2011 đã chọn review thật có phân bố độ dài khớp với review giả, nên đây là kết quả của cách dựng dữ liệu. Mô hình không ăn gian được bằng độ dài; độ dài chỉ khác theo cực tính (review chê dài hơn).
- Hành động: Không cần báo riêng tập con khớp độ dài cho Tầng 2; vẫn tách lỗi theo cực tính.
- Nguồn số: `eda_summary.json` › `eda_02` (`eda_02_length_s1.png`).

### eda_03_length_sources
- Câu hỏi: Độ dài S1 (khách sạn) so với S2 (sản phẩm) ra sao, có lệch lĩnh vực không?
- Số: median / p95: Thật (S1) 130 / 316; Giả (S1) 128 / 292; AI (S2-CG) 35 / 211; Người (S2-OR) 43 / 261. Dài hơn 256 từ: 3,8% train (S1: 9,9%).
- Nhận định nghiệp vụ: Review khách sạn dài hơn review sản phẩm rõ rệt. Ở tập 3 lớp, mô hình có thể tách S1 với AI bằng độ dài và chủ đề thay vì cách viết: đó là lối tắt lĩnh vực.
- Hành động: Tầng 1 chỉ train trên S2 (quyết định PR #38). Báo Macro-F1 3 lớp kèm cảnh báo lệch lĩnh vực. Chọn max_length 512 nếu GPU cho phép, vì S1 dài.
- Nguồn số: `eda_summary.json` › `eda_03` (`eda_03_length_sources.png`).

### eda_04_log_odds
- Câu hỏi: Những từ nào phân biệt review Thật với Giả?
- Số: log-odds có tiên nghiệm Dirichlet (Monroe et al. 2008) trên 1.971 từ (≥ 5 lần). |z| ≥ 1,96: 158 từ nghiêng Giả, 179 từ nghiêng Thật. Giả: `my`, `chicago`, `luxury`, `hotel`, `seemed`, `to`, `staying`, `wanted`, `their`, `luxurious`. Thật: `is`, `location`, `floor`, `small`, `great`, `michigan`, `on`, `no`, `walk`, `street`. Bảng đủ: `eda_04_log_odds_that_gia.csv`.
- Nhận định nghiệp vụ: Lặp lại đúng phát hiện của Ott 2011: review giả kể chuyện bản thân (`my`), dùng từ chung chung về khách sạn và tên thành phố/tên khách sạn (`chicago`, `luxury`, `hotel`); review thật mô tả chi tiết không gian, vị trí (`location`, `floor`, `small`, `street`, `michigan`). Không cần ngưỡng Bonferroni vì đây là mô tả, không phải kiểm định chọn đặc trưng.
- Hành động: Đặc trưng n-gram/TF-IDF chỉ fit trong fold. Chú ý tên riêng: mô hình có thể học `chicago`/tên khách sạn; đã chia theo khách sạn nên test đo được việc này.
- Nguồn số: `eda_summary.json` › `eda_04` (`eda_04_log_odds.png`).

### eda_05_ott_signals
- Câu hỏi: Các tín hiệu Ott 2011 nêu (ngôi 1, không gian, chi tiết cụ thể) có xuất hiện trong train không?
- Số (trên 100 từ, Giả vs Thật, p Mann–Whitney): Ngôi 1 số ít: 1,68 vs 0,92 (p = 1.4e-18); Từ không gian: 2,36 vs 3,75 (p = 3.3e-22); Ngữ cảnh ngoài lề: 0,97 vs 0,62 (p = 8.8e-04); Từ cảm thán/tột bậc: 1,01 vs 0,73 (p = 1.3e-04); Chữ số (chi tiết cụ thể): 0,75 vs 2,39 (p = 4.0e-28).
- Nhận định nghiệp vụ: Cả 5 tín hiệu khác biệt có ý nghĩa và cùng chiều với Ott 2011: người viết thuê không ở khách sạn thật nên thiếu chi tiết không gian và con số, bù lại bằng kể về bản thân và lý do chuyến đi.
- Hành động: Đưa 5 tỷ lệ này vào ứng viên đặc trưng làm giàu (Bước 5), kiểm định lại trong fold.
- Nguồn số: `eda_summary.json` › `eda_05` (`eda_05_ott_signals.png`).

### eda_06_hotels
- Câu hỏi: Theo từng khách sạn, độ dài và cách nhắc tên khách sạn khác nhau thế nào?
- Số: 12 khách sạn train; median số từ theo khách sạn × nhãn từ 107 đến 148; Giả dài hơn Thật ở 4/12 khách sạn. Review nhắc đúng tên khách sạn (khớp chuỗi `entity`): Giả 69,2% vs Thật 44,3%. Từ đặc trưng từng khách sạn: `eda_06_tu_dac_trung_khach_san.csv`.
- Nhận định nghiệp vụ: Chênh độ dài không ổn định giữa khách sạn. Tín hiệu bền là việc nhắc tên khách sạn: người viết thuê lặp tên khách sạn được giao. Từ đặc trưng từng khách sạn đứng đầu là chính tên khách sạn, nên nếu chia ngẫu nhiên, mô hình sẽ học tên khách sạn.
- Hành động: Giữ chia theo khách sạn (task 11). Phân tích lỗi báo F1 theo khách sạn test.
- Nguồn số: `eda_summary.json` › `eda_06` (`eda_06_hotels.png`).

### eda_07_sentiment
- Câu hỏi: Cảm xúc (VADER) khác nhau thế nào theo cực tính và nhãn?
- Số: median compound: Thật pos 0,973; Giả pos 0,976; Thật neg 0,213; Giả neg -0,140.
- Nhận định nghiệp vụ: Ở review tích cực, Thật và Giả gần như giống nhau. Ở review tiêu cực, review Giả tiêu cực hơn review Thật. Giả thuyết (chưa kiểm): review thật chê nhưng vẫn kể điểm tốt, review giả chê một chiều.
- Hành động: Báo kết quả Tầng 2 tách theo cực tính; điểm cảm xúc là ứng viên đặc trưng cho phần tiêu cực.
- Nguồn số: `eda_summary.json` › `eda_07` (`eda_07_sentiment.png`).

### eda_08_similarity
- Câu hỏi: Có review gần trùng không, và review gần nhau có cùng nhãn không?
- Số: cosine TF-IDF lớn nhất giữa 2 review S1 train 0,837; 0 cặp ≥ 0,9. Median độ giống với láng giềng gần nhất cùng lớp 0,156, khác lớp 0,139; láng giềng gần nhất cùng lớp ở 70,0% review.
- Nhận định nghiệp vụ: Không còn gần trùng sau khử trùng task 10. Lớp chỉ tách nhẹ theo từ vựng bề mặt (1-NN khoảng 70%, so với 50% đoán bừa), nhưng là mốc dưới thấp hơn nhiều so với SVM n-gram của Ott 2011 (gần 90%).
- Hành động: Không khử trùng thêm. Dùng 1-NN TF-IDF làm mốc dưới cho Tầng 2.
- Nguồn số: `eda_summary.json` › `eda_08` (`eda_08_similarity.png`).

### eda_09_missing
- Câu hỏi: Tỷ lệ thiếu theo cột và tầng có cấu trúc gì?
- Số: cột thiếu 0% ở một nguồn và 100% ở nguồn kia: `rating`, `category_raw`, `polarity`, `ott_fold`, `y_t2`, `cluster_dup_id`. Lệch tỷ lệ thiếu giữa hai lớp trong cùng nguồn tối đa 0,00%.
- Nhận định nghiệp vụ: Thiếu hoàn toàn theo nguồn, không theo nhãn trong nguồn. Mọi cờ 'thiếu X' là cờ nguồn: dùng cho Tầng 1 là học S1/S2.
- Hành động: Chỉ `text` vào mô hình (`model_input()` trong `src/data/columns.py`, có test).
- Nguồn số: `eda_summary.json` › `eda_09` (`eda_09_missing.png`).

## Bảng tiền xử lý (phát hiện – hành động – lý do)

| Phát hiện | Hành động | Lý do |
|---|---|---|
| Cột thiếu hoàn toàn theo nguồn: rating, category_raw, polarity, ott_fold, y_t2, cluster_dup_id (hình 9); domain/entity/polarity đoán nguồn AUC 1,00 | Chỉ đưa `text` vào mô hình qua `src.data.columns.model_input()`; mọi cột khác vai trò nhan/cam/ky_thuat/phan_tich | Cột metadata chỉ mã hoá nguồn S1/S2 → Tầng 1 học nguồn thay vì AI/Người |
| Khoảng trắng đôi và xuống dòng chỉ có ở S2 (s_leak task 10) | Chuẩn hoá khoảng trắng bắt buộc trong `preprocess()` (task 26) | Dấu vết thu thập, lộ nguồn (quyết định PR #38) |
| Dấu câu cuối: đoán y_t1 AUC 0,77 (s_leak task 10) | Tầng 1 báo thêm bản bỏ dấu câu cuối (ablation) | GPT-2 bị cắt giữa câu, không tổng quát cho LLM hiện đại |
| S1 (khách sạn) và S2 (sản phẩm) khác độ dài: median Thật 130, AI 35, OR 43 từ (hình 3); đoán nguồn bằng độ dài AUC 0,83 | Tầng 1 chỉ train trên S2; tập 3 lớp báo kèm cảnh báo lệch lĩnh vực | Lối tắt lĩnh vực làm số 3 lớp đẹp giả |
| Review Giả nhắc tên riêng nhiều hơn (top log-odds phía Giả có chicago, hilton; nhắc tên khách sạn Giả 69% vs Thật 44%) (hình 4, 6) | Giữ nguyên trong văn bản (là tín hiệu thật của review dàn dựng); chia theo khách sạn để test là khách sạn chưa thấy (task 11) | Không để mô hình nhớ tên khách sạn của train |
| Tín hiệu Ott 2011 lặp lại: Giả nhiều ngôi 1 số ít, ít từ không gian và chữ số (hình 5, p < 0,001) | Đưa vào danh sách ứng viên đặc trưng làm giàu (LIWC-lite); fit trong fold | Có cơ sở lý thuyết, đã kiểm trên train |
| Không có cặp gần trùng trong S1 train (cosine max 0,84); láng giềng gần nhất cùng lớp 70% (hình 8) | Không cần khử trùng thêm; baseline k-NN TF-IDF làm mốc dưới | Khử trùng task 10 đã đủ |
| 10% review S1 dài hơn 256 từ (hình 3) | Không cắt tay; chọn max_length theo tỷ lệ này (256 hoặc 512) | Quyết định cắt thuộc mô hình |
| Mỗi ô khách sạn × cực tính × nhãn cân bằng (task 11) | Không cần class weight ở Tầng 2; bootstrap phân tầng theo khách sạn × nhãn × cực tính | OpSpam dàn dựng 50/50 |

Bảng đủ: `tien_xu_ly.csv`. Từ điển dữ liệu (kèm vai trò mô hình): `tu_dien_du_lieu.csv`.
