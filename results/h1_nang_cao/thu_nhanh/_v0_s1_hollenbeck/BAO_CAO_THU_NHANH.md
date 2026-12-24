# Task 31: thử nhanh các ứng viên làm giàu của Hướng 1

Người làm: Lên. Ngày: 05/12/2026. Ứng viên lấy từ PRE_REGISTRATION §3.1 (task 28).

- **Code:**
  - `03_SourceCode/src/enrich/candidates.py`
  - `scripts/05_thu_nhanh_lam_giau.py`: phần nặng chạy trên Kaggle T4, kernel private `ds317-t31-thu-nhanh`.
  - `scripts/06_thu_nhanh_g3.py`
  - `scripts/07_g1_probe_u1_u2.py`: probe G1 cho U1, U2 (bổ sung sau khi merge, xem mục 3).
  - `notebooks/06_thu_nhanh_lam_giau.ipynb`: chạy lại toàn bộ và giữ output.
- **Bảng gửi Kiệt để chốt E1, E2 (task 36):** `g3_thu_nhanh_seed317.csv`, kèm `g1_probe.csv`, `g1_probe_u1_u2.csv`, `g2_tong_hop.csv`, `g4_psi.csv`.
- Không dùng LLM, nên plan mục 9.5 không áp dụng.
- Không mở test. Seed 317.

## 1. Cách thử

- **Mô hình:** LightGBM (300 cây, lr 0,05). Chạy qua `run_contexts` của task 30. Chấm trên val với 1 seed (317).
- **Khoảng tin cậy:** CI95 dùng bootstrap ghép cặp theo `group_id`, B = 2000.
- **Cột Raw (cột nền):**
  - LightGBM không nhận văn bản thô. Vì vậy Raw dùng `txt_score`: xác suất lớp dương của TF-IDF+LR theo công thức baseline task 26.
    - Trên train, `txt_score` tính OOF theo `fold`.
    - Trên val, dùng mô hình fit trên toàn train.
  - Tầng 2 có thêm 6 cột meta S1 của `preprocess`.
- **Phạm vi từng tầng:**
  - Tầng 1 dùng mọi dòng, nhãn AI/Người.
  - Tầng 2 chỉ dùng S1, nhãn Giả/Thật.
- **Ứng viên:**
  - U1 (`e_nhom`) và U2 (`e_hq`) lấy từ task 30.
  - U1 ở Tầng 1 bỏ 4 cột liên quan đến rating hoặc nhãn: `rating_dev`, `iqr_rating_flag`, `cluster_fake_rate_*`.
- **Phạm vi bài thử:** Đây là thử nhanh 1 seed, đúng như CHI_TIET task 31. G3 chính thức (5 seed, cùng chiều trên 5 fold, đối chứng xáo trộn) thuộc task 38 (2×2 H0–H3). Task 37 là D0–D3 phần Cơ bản, không xét U3–U5.

## 2. Kết quả Δ Macro-F1 trên val

| Tầng | Ngữ cảnh | Macro-F1 | Δ so với Raw | CI95 | FPR tố oan |
|---|---|---|---|---|---|
| T1 | Raw | 0,9437 | – | – | 0,023 |
| T1 | +U1 E_Nhóm (bỏ cột rating/nhãn) | 0,9528 | **+0,0091** | [+0,0056; +0,0128] | 0,018 |
| T1 | +U3 E_LM_Style | 0,9697 | **+0,0261** | [+0,0219; +0,0305] | 0,013 |
| T2 | Raw | 0,6340 | – | – | 0,672 |
| T2 | +U1 E_Nhóm | 0,6264 | −0,0076 | [−0,0142; +0,0003] | 0,682 |
| T2 | +U2 E_HQ | 0,6320 | −0,0020 | [−0,0110; +0,0086] | 0,678 |
| T2 | +U4 E_Sem_Context | 0,6266 | −0,0075 | [−0,0151; +0,0031] | 0,691 |
| T2 | +U5 EDA (dọc, 6.694 dòng) | 0,6495 | +0,0154 | [−0,0219; +0,0504] | 0,537 |
| T2 | Nhân bản đối chứng, cùng 6.694 dòng | 0,6515 | +0,0174 | [−0,0201; +0,0531] | 0,542 |
| T2 | +U5 back-translation (dọc, 5.880 dòng) | 0,6499 | +0,0159 | [−0,0158; +0,0461] | 0,558 |
| T2 | Nhân bản đối chứng, cùng 5.880 dòng | 0,6537 | +0,0197 | [−0,0115; +0,0488] | 0,557 |

**Nhận xét:**
- Tầng 1:
  - U3 tăng rõ nhất, CI95 không chứa 0.
  - U1 tăng ít hơn nhưng cũng có ý nghĩa.
- Tầng 2:
  - Không ứng viên ngang nào có lợi; U1, U2 và U4 đều có Δ ≤ 0.
  - U5 có tăng, nhưng **không hơn đối chứng nhân bản**: chép nguyên văn cùng số dòng còn tăng nhiều hơn một chút.
  - Như vậy phần lợi của U5 đến từ việc cân bằng lớp, không đến từ nội dung mới. U5 không qua điều kiện đối chứng của PRE_REG §3.3.2.

## 3. Cổng G1 (probe rò rỉ), LR 5-fold OOF chỉ trên đặc trưng mới

| Ứng viên | Probe | AUC | Kết luận |
|---|---|---|---|
| U3 | source (S1/S2), mọi dòng | 0,776 | cần giải thích (0,70–0,90) |
| U3 | y_t1 (AI/Người) | 0,933 | **chặn theo câu chữ (≥ 0,90)** |
| U3 | source, chỉ trong dòng Người | 0,690 | đạt |
| U4 | y_t2, chỉ để tham khảo | 0,625 | – |
| U1 (bộ cột Tầng 1) | source (S1/S2), mọi dòng | 0,763 | cần giải thích (0,70–0,90) |
| U1 (bộ cột Tầng 1) | y_t1 (AI/Người) | 0,774 | cần giải thích (0,70–0,90) |
| U1 (bộ cột Tầng 1) | source, chỉ trong dòng Người | 0,745 | cần giải thích (0,70–0,90) |
| U1 (đủ cột, Tầng 2, S1) | y_t2, chỉ để tham khảo | 0,673 | – |
| U2 (Tầng 2, S1) | y_t2, chỉ để tham khảo | 0,542 | – |
| U5-EDA | dòng sinh với dòng gốc (phong cách) | 0,543 | đạt |
| U5-BT | dòng sinh với dòng gốc (phong cách) | 0,547 | đạt |

**G1 cho U1, U2 (bổ sung, `g1_probe_u1_u2.csv`):**
- Bản đầu của task 31 chưa đo G1 cho U1, U2. Bảng trên đo cùng cách với U3, trên đúng bộ cột đã đưa vào G3 ở mục 2.
- U1 ở Tầng 1 không bị chặn (mọi AUC < 0,90) nhưng cả ba probe nằm trong vùng 0,70–0,90, nên theo PRE_REG §3.2 phải giải thích bằng cơ chế nội dung.
- Khác U3, probe source trong dòng Người của U1 vẫn 0,745: U1 mang thông tin nguồn S1/S2 ngoài phần do lớp AI.
  - Thử từng cột: không cột nào vượt 0,66; cao nhất là `gmm_p4` 0,657 và `gmm_p2` 0,650. Bỏ `len_log`, `iqr_len_flag` vẫn còn 0,738.
  - Như vậy tín hiệu nguồn đến từ vị trí cụm GMM trong không gian văn bản (chủ đề/miền của hai nguồn khác nhau), không phải từ độ dài.
- U1 ở Tầng 2 và U2 chỉ dùng trên S1, nên source và y_t1 là hằng: G1 như định nghĩa không áp dụng. Probe y_t2 chỉ để tham khảo; `cluster_fake_rate_*` là mã hoá nhãn OOF nên có tín hiệu y_t2 là chủ ý.

**Điểm cần Kiệt quyết (mâu thuẫn trong pre-registration):**
- G1 chặn mọi đặc trưng có probe `y_t1` ≥ 0,90.
- Nhưng U3 là đặc trưng phát hiện văn bản AI, nên đoán được AI/Người chính là mục đích của nó. Áp đúng câu chữ thì mọi đặc trưng Tầng 1 tốt đều bị chặn.
- Probe source trong cùng lớp Người chỉ 0,690. Như vậy U3 không học đặc điểm riêng của nguồn S2: AUC 0,776 trên mọi dòng chủ yếu do S2 có lớp AI.
- Mình đề nghị: với Tầng 1, G1 chỉ xét probe source trong cùng nhãn. Mình **không tự sửa ngưỡng**.
- Cập nhật: ở task 36, Kiệt áp G1 đúng câu chữ, nên U3 không được chọn (PRE_REG §4.1).

## 4. Cổng G2 (trung thực nhãn) cho U5

Nguồn sinh là 9.135 dòng `Human_Authentic` S1 trong train, mỗi dòng 1 bản cho mỗi phương pháp. Nhật ký từng dòng ở `g2_log_{eda,bt}.csv.gz`, có cột `ly_do_loai`.

| Phương pháp | Qua G2 | Tỷ lệ loại | SBERT TB | SBERT < 0,85 | Lật nhãn T2 | p_AI tăng > 0,05 | Kết luận |
|---|---|---|---|---|---|---|---|
| EDA α = 0,1 | 6.694 | 26,7% | 0,919 | 15,2% | 5,3% | 1,9% | TRƯỢT vì lật nhãn ≥ 5% |
| Back-translation en→de→en | 5.880 | 35,6% | 0,907 | 18,5% | 10,3% | 6,7% | TRƯỢT vì loại > 30% và lật nhãn ≥ 5% |

- **Cách đo lật nhãn:**
  - Đo trên mọi cặp, trước khi lọc. Các dòng được giữ thì không lật nhãn, vì lọc theo từng dòng.
  - PRE_REG ghi "tỷ lệ lật nhãn < 5%" mà không nói đo trước hay sau lọc. Mình đo ở mức phương pháp, trước lọc, tức là cách chặt hơn. Kiệt xác nhận giúp cách hiểu này.
  - EDA chỉ vượt ngưỡng 0,3 điểm %.
- **Giám khảo:** dùng cùng công thức baseline task 26: g1 là TF-IDF+LR dự đoán `y_t1`; g2_text là TF-IDF+LR trên S1 dự đoán `y_t2`.
  - Hai mô hình fit OOF theo fold, nên cả câu gốc x và câu sinh x' đều chưa được giám khảo nhìn thấy.
  - Lý do fit lại: checkpoint `pipeline_v0_baselines.joblib` không có ở máy. Thay đổi này ghi trong `nhat_ky_thay_doi.md`.
- **Dữ liệu dòng sinh:**
  - Mỗi dòng sinh có `review_id` mới (`…__aug_eda` hoặc `…__aug_bt`), cùng `source_review_id`, `is_aug` và `aug_method`.
  - Các cột `fold`, `group_id`, `product_id`, `rating` và nhãn được chép từ dòng gốc, để OOF ở task 38 không rò.
  - `review_title` giữ nguyên.
- **Ghi chú về back-translation:**
  - Dịch theo từng câu, vì Marian cắt đầu vào ở khoảng 512 token.
  - 6,3% dòng EDA và 6,0% dòng BT trùng nguyên văn câu gốc, ví dụ câu quá ngắn. Các dòng này bị loại.

## 5. Cổng G4 (phần PSI train → val)

- Mọi đặc trưng của U3 và U4 có PSI < 0,01. PSI lớn nhất là 0,0065, thuộc `sem_max_sim_other_asin`.
- Như vậy đạt ngưỡng < 0,10.
- Chưa đo `S_san+` (phần còn lại của G4). Phần này thuộc task 38.

## 6. File bàn giao (`04_Data/enriched/`, không commit vì nằm trong gitignore)

| File | Số dòng | content sha256 (16 ký tự đầu) |
|---|---|---|
| `u3_lm_style.parquet` (train + val) | 75.936 | `e4cd1e60a500a0c1` |
| `u4_sem_context.parquet` (S1 train + val) | 41.620 | `b7f61d9287856c63` |
| `u5_aug_eda.parquet` (dòng qua G2) | 6.694 | `542176d649b9e847` |
| `u5_aug_bt.parquet` (dòng qua G2) | 5.880 | `6faf2a17f2944714` |

**Cách tính đặc trưng:**
- **U3:**
  - Hạng token theo GPT-2 (gpt2, 124M), cắt ở 256 token. Gồm tỷ lệ top-10/100/1000/còn lại và log-perplexity.
  - Thêm Flesch, TTR, tỷ lệ từ dừng, độ dài câu và độ dài từ, tính tay bằng regex, không dùng textstat.
  - Không fit tham số nên không cần OOF.
- **U4:**
  - `sem_max_sim_other_asin`: cosine SBERT lớn nhất tới review S1 trong train **khác sản phẩm**.
    - Với dòng train, láng giềng chỉ lấy từ fold khác. Khi đó nhóm láng giềng giống như lúc chấm val, và không có láng giềng cùng `group_id`.
  - `sem_title_body`: cosine SBERT giữa tiêu đề và thân review, bằng 0 nếu không có tiêu đề.
  - Thêm tỷ lệ đại từ ngôi 1, dấu cảm thán, từ so sánh nhất, và VADER.
- **Test:** chưa chấm. Các hàm trong `candidates.py` nhận DataFrame bất kỳ, nên chấm test được ở T6.

## 7. Đề xuất cho task 36 (Kiệt chốt)

- **E1, Tầng 1:** U3 E_LM_Style. Δ = +0,026 với CI95 dương, FPR tố oan giảm từ 0,023 xuống 0,013. Cần Kiệt quyết điểm G1 ở mục 3 trước.
- **E2:** chưa có ứng viên Tầng 2 qua được.
  - U1, U2, U4 có Δ ≤ 0.
  - U5 trượt G2 và không hơn đối chứng nhân bản.
  - Ứng viên còn lại là U1 ở Tầng 1 (+0,009). G1 của U1 không chặn nhưng cần giải thích (mục 3); còn thiếu đối chứng xáo trộn và 5 seed.
- **Kết quả âm:** ghi trung thực theo PRE_REG §3.2 G3.
