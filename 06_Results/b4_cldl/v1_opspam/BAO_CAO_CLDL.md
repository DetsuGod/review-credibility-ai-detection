# Bước 4: đo lường, cải thiện và giám sát CLDL trên v1-opspam (task 21)

- **Người làm:** Lên. **Dữ liệu:** v1-opspam = S1 OpSpam v1.4 (Ott 2011, 2013) và S2 Salminen 2022.
- **Code:** `03_SourceCode/src/quality/dq.py` chứa 6 khía cạnh, `acctempo.py`, và `scripts/03_cldl.py`. **Notebook:** `notebooks/04_cldl.ipynb`.
- **Phạm vi đọc:** train và val qua `load_split(..., processed_dir=04_Data/processed/v1_opspam)`, có kiểm hash. Không mở test.
- **Bản v0** (S1 Hollenbeck) nằm ở `../_v0_s1_hollenbeck/` và tag `v0-s1-hollenbeck`. Không trộn số hai bản.

## 1. Hạt dữ liệu, bộ quy tắc, phiên bản

- **Hạt:** 1 review. Mỗi khía cạnh cho điểm từng dòng trong [0; 1]; NaN nghĩa là quy tắc không áp dụng cho dòng đó. Điểm bảng là trung bình các dòng có áp dụng (C4 §4.2, §9).
- **Bộ quy tắc:** [`QUALITY_RULES.csv`](QUALITY_RULES.csv), gồm 25 quy tắc Q-01 đến Q-25, giữ format cũ. Tỷ lệ đạt từng quy tắc theo phiên bản ở [`ty_le_dat_theo_quy_tac.csv`](ty_le_dat_theo_quy_tac.csv).
  - **Bỏ:** các quy tắc gắn với metadata của S1 cũ (tiêu đề, sản phẩm, ngày đăng, helpful, ảnh, luôn 5 sao).
  - **Thêm:** Q-21 độ dài ≥ 150 ký tự (tiêu chí chọn review của Ott 2011); Q-22 ký tự lạ; Q-23 đủ 20 review mỗi ô khách sạn × cực tính × nhãn; Q-24 kiểu người viết khớp nhãn; Q-09 Timeliness ở mức nguồn.
- **Phiên bản:**

  | Phiên bản | Cách tạo | Số dòng |
  |---|---|---:|
  | V0 | Thô: đọc lại file gốc, chuẩn hoá về lược đồ v1, chưa khử trùng | 42.032 |
  | V1 | V0 + chuẩn hoá văn bản (`normalize_text`) + bỏ hậu tố `_5` của danh mục S2 | 42.032 |
  | V2 | V1, chỉ giữ các dòng có trong bộ task 10 (đã khử trùng chính xác và gần trùng) | 41.968 |

## 2. Sáu khía cạnh ([`diem_6_khia_canh_theo_phien_ban.csv`](diem_6_khia_canh_theo_phien_ban.csv))

| Phiên bản | Completeness | Uniqueness | Timeliness | Validity | Accuracy | Consistency |
|---|---:|---:|---:|---:|---:|---:|
| V0 | 0,8397 | 0,9985 | 0,0000 | 0,9274 | 0,9914 | 0,7595 |
| V1 | 0,8397 | 0,9985 | 0,0000 | 0,9999 | 0,9914 | 1,0000 |
| V2 | 0,8397 | 1,0000 | 0,0000 | 0,9999 | 0,9914 | 0,9996 |

Bảng theo nguồn: [`diem_6_khia_canh_theo_nguon.csv`](diem_6_khia_canh_theo_nguon.csv). Bảng theo 4 nhóm nhãn (S1-That, S1-Gia, S2-AI, S2-Nguoi): [`diem_6_khia_canh_theo_nhan.csv`](diem_6_khia_canh_theo_nhan.csv).

- **Completeness 0,84 do S2 không có `polarity`.** Đây là cột của lược đồ chung, nên mỗi dòng S2 thiếu 1/6 ô bắt buộc (điểm 0,833). S1 OpSpam đủ cả 6 cột. Kiểu thiếu này trùng khít với nguồn: [`ty_le_thieu_theo_nhan.csv`](ty_le_thieu_theo_nhan.csv) cho thấy S1 thiếu `rating` và `category_raw` 100%, S2 thiếu `polarity` và `ott_fold` 100%. Task 10 đo được `s_leak` AUC 1,0 với nguồn; mục 3 xử lý điểm này.
- **Validity V0 0,93 → V1 1,00 nhờ chuẩn hoá văn bản.**
  - Q-15 (khoảng trắng đôi, xuống dòng, nháy cong): V0 có 21.180 dòng vi phạm, toàn bộ ở S2. S2-AI vi phạm nhiều hơn S2-Nguoi, đây là dấu vết định dạng lộ lớp (EDA task 12).
  - Q-13 (HTML entity): 167 dòng.
  - Còn lại sau chuẩn hoá: 2 dòng dưới 3 từ (Q-14) và 1 review OpSpam dưới 150 ký tự (Q-21).
  - Q-22 (ký tự lạ) tăng từ 4 lên 14 dòng sau chuẩn hoá vì `html.unescape` biến `&eacute;` thành `é`. Đây là ký tự hợp lệ; quy tắc chỉ ở mức `info`.
- **Consistency V0 0,76 → V1 1,00.**
  - Ở V0, toàn bộ 40.432 dòng S2 vi phạm Q-18 vì danh mục ghi kèm hậu tố 5-core `_5`; bỏ hậu tố là hết.
  - V2 còn 0,9996 vì Q-23: khử trùng bỏ 4 review OpSpam trùng nhau, nên 3 ô khách sạn × cực tính × nhãn còn 19 hoặc 18 review. Tổng cộng 56 dòng nằm trong ô không đủ 20. Đây là điều kiện đúng: bỏ bản trùng làm lệch thiết kế cân bằng 20/ô, nên phải ghi lại.
- **Uniqueness:** V0 có 31 dòng trùng chính xác (4 ở S1) và 33 dòng gần trùng (Jaccard ≥ 0,9); V2 bằng 1,0. Không có nhóm trùng mâu thuẫn nhãn. Q-07 (trùng giữa các tập) đã kiểm ở task 11: 0 `review_id`, văn bản hay nhóm chung giữa train, val và test.
- **Timeliness = 0 ở mọi nguồn.** Đây là giới hạn của dữ liệu, không phải lỗi. Công thức là max(0; 1 − tuổi/độ biến động), với độ biến động bằng chu kỳ thế hệ LLM ≈ 2,0 năm (GPT-2 02/2019 → GPT-3 05/2020 → GPT-4 03/2023).
  - Năm thu thập: OpSpam 2011, S2-OR 2018, S2-CG (GPT-2) 2019.
  - Mọi nguồn đều cũ hơn một chu kỳ, tức các bộ benchmark này có trước khi review giả viết bằng LLM đời mới trở nên phổ biến.
  - S1 không có ngày của từng review, nên chỉ đo được ở mức nguồn.
- **Accuracy 0,9914**, gồm hai điều kiện: (1) nhãn tầng khớp ánh xạ nguồn (Q-16), đạt 100%; (2) confident learning (Q-25), xem mục 2.1.

### 2.1 Accuracy: confident learning trên OOF baseline ([`accuracy_cleanlab_theo_nhan.csv`](accuracy_cleanlab_theo_nhan.csv), [`nghi_sai_nhan_cleanlab.csv`](nghi_sai_nhan_cleanlab.csv))

`cleanlab.filter.find_label_issues` chạy trên xác suất OOF do chính script task 13 và task 14 sinh ra (không huấn luyện lại):

- **Tầng 1:** `oof_tier1_baseline_v1_opspam_s2.parquet`, 28.259 dòng S2. Macro-F1 OOF 0,925224, khớp nhật ký `T13_t1_tfidf_lr_oof_v1_opspam_s2`.
- **Tầng 2:** `oof_v1_opspam_tfidf_text.parquet`, 959 dòng S1. Macro-F1 0,872698, khớp `T14_v1_opspam_tfidf_text_oof`.

Script dừng nếu `review_id` hoặc Macro-F1 lệch. SHA-256 hai file ghi trong `cldl_summary.json` vì parquet không commit.

| Tầng | Nhãn | n | Nghi sai | Accuracy |
|---|---|---:|---:|---:|
| T1 | Nguoi (S2-OR) | 14.150 | 99 | 0,9930 |
| T1 | AI (S2-CG) | 14.109 | 240 | 0,9830 |
| T2 | That | 479 | 12 | 0,9749 |
| T2 | Gia | 480 | 11 | 0,9771 |

- Chỉ đo, không sửa nhãn. Dòng nghi sai là dòng mà baseline TF-IDF + LR đoán ngược với độ tự tin cao, chưa chắc là nhãn sai thật.
- Lớp AI bị nghi sai nhiều gấp 2,4 lần lớp Người. Lý do khả dĩ: một số đoạn GPT-2 sinh ra ngắn và đọc tự nhiên.
- Ở Tầng 2 hai lớp bị nghi sai gần như bằng nhau (2,5% và 2,3%).
- Accuracy mức hạt chỉ dùng điều kiện (2) cho các dòng có OOF (train); dòng val chỉ dùng điều kiện (1).

### 2.2 Lô giả lập ([`cldl_theo_lo_gia_lap.png`](cldl_theo_lo_gia_lap.png), [`diem_theo_lo_gia_lap.csv`](diem_theo_lo_gia_lap.csv))

10 lô chia theo thứ tự `review_id`. **Lô là giả lập**, vì dữ liệu không có trục thời gian nạp.

- Do `review_id` S1 đứng trước S2, lô 0 gồm S1 và phần đầu S2, còn lô 1 đến 9 chỉ có S2.
- Completeness và Consistency của lô 0 khác các lô sau là do khác nguồn, không phải chất lượng trôi theo thời gian.
- Hình dùng để minh hoạ cách giám sát theo lô cho trang BI (task 43).

## 3. Bốn cách cải thiện, đo trước/sau ([`truoc_sau_cai_thien.csv`](truoc_sau_cai_thien.csv), [`.png`](truoc_sau_cai_thien.png))

Đo lại bằng **cùng** hàm `score_quality` sau mỗi bước, cộng dồn:

| Bước | Số dòng | Completeness | Uniqueness | Validity | Accuracy | Consistency |
|---|---:|---:|---:|---:|---:|---:|
| V0 (thô) | 42.032 | 0,8397 | 0,9985 | 0,9274 | 0,9914 | 0,7595 |
| + (1) chuẩn hoá văn bản, danh mục | 42.032 | 0,8397 | 0,9985 | 0,9999 | 0,9914 | 1,0000 |
| + (2) khử trùng chính xác | 42.001 | 0,8397 | 0,9992 | 0,9999 | 0,9914 | 0,9996 |
| + (3) khử gần trùng | 41.968 | 0,8397 | 1,0000 | 0,9999 | 0,9914 | 0,9996 |
| + (4) điền khuyết `polarity` cho S2 từ rating | 41.968 | 1,0000 | 1,0000 | 0,9999 | 0,9914 | 0,9996 |

**So sánh các cách điền khuyết `polarity` của S2** ([`dien_khuyet_so_sanh.csv`](dien_khuyet_so_sanh.csv)) trên train V2. Phần này thay cho phần điền khuyết cột S1 cũ của plan. `s_leak` = 1 − AUC của probe LR học từ `polarity` (mã one-hot, 5-fold); giá trị 0,5 nghĩa là không có lối tắt.

| Cách | Completeness | AUC đoán nguồn | AUC đoán AI/Người | Tỷ lệ pos ở S2 |
|---|---:|---:|---:|---:|
| Không điền | 0,8388 | 1,000 | 0,531 | — |
| Mode | 1,0000 | 0,741 | 0,515 | 1,00 |
| Hằng số "(khong co)" | 1,0000 | 1,000 | 0,531 | 0,00 |
| Rút từ phân phối S1 | 1,0000 | 0,481 | 0,493 | 0,50 |
| Suy từ rating (4–5 sao pos, 1–2 neg, 3 sao rút ngẫu nhiên) | 1,0000 | 0,667 | 0,507 | 0,85 |
| Chặn ở đầu vào mô hình (`columns.py`: `polarity` vai trò `phan_tich`) | — | 0,500 | 0,500 | — |

- Điền hằng số làm Completeness lên 1,0 nhưng không bớt rò rỉ (AUC vẫn 1,0), vì giá trị điền thành chỉ báo nguồn mới. Đây là "cách thông thường" mà plan 7.4 cảnh báo.
- Rút ngẫu nhiên từ phân phối S1 xoá được rò rỉ (AUC 0,48) nhưng gán cực tính sai nghĩa cho S2.
- Suy từ rating giữ được nghĩa nhưng còn AUC 0,667, vì S2 có 85% review 4–5 sao còn OpSpam cân bằng 50/50.
- **Chốt:** điền theo rating chỉ để báo cáo và tách kết quả theo cực tính. Mô hình không nhận cột này: `model_input()` của task 12 chỉ cho `text` đi qua, nên `s_leak` ở đầu vào mô hình bằng 0,5 bất kể cách điền.

## 4. AccTEMPO ([`acctempo_cau_hinh.csv`](acctempo_cau_hinh.csv), [`acctempo_M2_M1.csv`](acctempo_M2_M1.csv), [`acctempo_mat_phang_chan_doan.png`](acctempo_mat_phang_chan_doan.png))

- **Tầng đo:** Tầng 2 (Thật/Giả trên 959 dòng S1 train, chấm 319 dòng S1 val). Bản v0 đo ở Tầng 1. Đổi sang Tầng 2 vì:
  - từ v1, Tầng 1 chỉ huấn luyện trên S2 (quyết định 05/12/2026);
  - phần dữ liệu thay đổi ở v1 là S1.
- **Pha P:** tiền tố văn bản 25/50/75/100% (P1–P4), trọng số pha (0,4; 0,3; 0,2; 0,1) như plan 7.3.
- **Hội đồng mô hình:** LR, NB-SVM, LightGBM trên TF-IDF (1–2 gram, min_df = 2), seed 317.
- **V0, V1:** một mô hình nhận mọi cột của bảng ngoài văn bản (`polarity`, `writer_type`), tức là chưa có cổng chặn cột. **V2:** đi qua `model_input()`, chỉ nhận văn bản.
- Công thức S_perf, S_san+, M3, M2, M1 đúng C4 §2.5 và §4.3; đã kiểm bằng số tính tay slide 25 và bài 3 trong `tests/test_quality.py`.

| Phiên bản | Macro-F1 TB | S_perf TB | S_san+ TB | s_leak | M2 P1 | M2 P2 | M2 P3 | M2 P4 | **M1** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V0 | 1,0000 | 1,0000 | 0,0000 | 0,000 | 0 | 0 | 0 | 0 | **0,0000** |
| V1 | 1,0000 | 1,0000 | 0,0000 | 0,000 | 0 | 0 | 0 | 0 | **0,0000** |
| V2 | 0,7734 | 0,7739 | 0,6506 | 0,500 | 0,7055 | 0,6983 | 0,7268 | 0,7344 | **0,7105** |

- **V0 và V1 đạt Macro-F1 = 1,0 nhưng M1 = 0.** Lý do: `writer_type` (turker/customer) được suy từ nhãn nên trùng 100% với nhãn, probe chỉ học trên các cột này đạt AUC 1,0 (s_leak = 0), và S_san+ là trung bình nhân nên về 0.
  - Trên mặt phẳng chẩn đoán, cả 24 điểm của V0 và V1 nằm ở Q2: hiệu năng cao, sức khoẻ thấp. Đây đúng là dấu hiệu "điểm cao vì lối tắt".
  - Đây là lý do task 12 đánh dấu `writer_type` là cột `cam`.
- **V2 (chỉ văn bản):** M1 = 0,7105. Macro-F1 P4 của LR là 0,8527, gần số val của baseline task 14 (0,8527).
  - S_san+ chỉ 0,65 vì s_ent thấp (0,33). LR và NB-SVM có s_ent khoảng 0,05: xác suất dồn sát 0,5, entropy chuẩn hoá gần 1, tức mô hình thiếu tự tin. Điều này khớp với ECE 0,28 mà task 14 báo cho baseline. LightGBM có s_ent 0,88.
  - M2 tăng nhẹ theo pha (0,706 → 0,734): đọc thêm văn bản thì tốt hơn, nhưng 25% đầu review đã chứa phần lớn tín hiệu.

## 5. Bàn giao

- **Cho Khánh (task 43):** `from src.quality import score_quality, summarize, psi`. Docstring có ví dụ; hàm nhận bảng theo lược đồ v1 (`review_id, source, benchmark, text, label_raw`, các cột khác nếu có).
- **Trang BI:** `src/quality/bi_metrics.py` đọc các bảng của bước này. PR này chỉ đổi một dòng trong file đó, `B4_DIR`, sang `06_Results/b4_cldl/v1_opspam/` (cùng tên file), để trang BI không hỏng khi bản v0 chuyển vào `_v0_s1_hollenbeck/`. Phần hiển thị cho v1 do Khánh làm lại ở task 43.
- **Cho task 29:** [`nghi_sai_nhan_cleanlab.csv`](nghi_sai_nhan_cleanlab.csv), dùng để đánh giá điểm ngoại lai.

## 6. Giới hạn

- **Timeliness** chỉ đo được ở mức nguồn và bằng 0 cho mọi nguồn (mục 2).
- **Lô giả lập** không phản ánh thời gian thật.
- **Confident learning** phụ thuộc baseline: dòng nghi sai là dòng TF-IDF + LR đoán ngược, chưa phải nhãn sai đã kiểm bằng tay. Tầng 2 chỉ có 959 dòng.
- **AccTEMPO V0/V1** dùng một cột trùng nhãn nên kết quả 0 là hiển nhiên. Giá trị của phần này là cho thấy bộ độ đo bắt được lối tắt mà Macro-F1 không thấy, không phải để so mô hình.
