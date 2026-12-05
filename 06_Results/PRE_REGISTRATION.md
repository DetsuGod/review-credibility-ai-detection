# PRE_REGISTRATION — Đăng ký trước giả thuyết, ngưỡng & cổng kiểm định

> **Nguyên tắc (Plan mục 1, 9, 10, 16):** Mọi ngưỡng chấp nhận, ứng viên làm giàu, ngưỡng cổng G1–G4, thiết kế đối chứng và giả thuyết cơ chế phải được **chốt trước khi chạy** thực nghiệm chính thức. Tuyệt đối không chạy ra kết quả rồi mới sửa ngưỡng hoặc viết lại lý do.

---

## 1. Thông tin nền & Mốc tham chiếu (H0 Raw)

- **Dữ liệu khoá (`04_Data/processed/HASHES.json`):**
  - `train`: `62.534` dòng (`7c77d1e0f744d984a4228710c341304214ce3afbd5f8cac2647d88af1bdc4cf7`)
  - `val`: `13.402` dòng (`46701431ce31d07c9be9220542fdee47d559c88f7ceb750e60c6e047e4cfb780`)
  - `test`: `13.401` dòng (`b7fbc540ac23befd880f13b324acc7acd0a8b91bb0af5cd710c39e8038fe7db1`) — **chưa mở**, chỉ đọc 1 lần ở T6 (Task 51).
- **Seed cố định (`03_SourceCode/configs/seeds.yaml`):**
  - Mặc định: `317`.
  - Chạy ổn định 5 seed: `[2026, 2027, 2028, 2029, 2030]`.
- **Mốc baseline `H0 Raw` trên `val` (`06_Results/nhat_ky_thuc_nghiem.csv`):**
  - **Tầng 1 (`TF-IDF + LR`, chỉ văn bản, Task 13):** `Macro-F1 = 0.937329` (`F1_AI = 0.901215`, `FPR = 0.0093`, `PR-AUC = 0.9711`).
  - **Tầng 2 (`TF-IDF + LR`, chỉ văn bản, Task 14):** `Macro-F1 = 0.569235` (`FPR = 0.7993`, `PR-AUC = 0.8470`).
  - **Tầng 2 (`TF-IDF + LR`, văn bản + metadata S1, Task 14):** `Macro-F1 = 0.609003` (`FPR = 0.7191`, `PR-AUC = 0.8609`; bản `class_weight="balanced"`: `Macro-F1 = 0.649279`, `FPR = 0.4336`).

---

## 2. Luật chọn mô hình & Ngưỡng chấp nhận *(Task 18 — Lâm đề xuất; chờ Kiệt chốt ở Task 20)*

- **Luật chọn mô hình chính (Plan §10.1–10.3):**
  - Chọn trên `val` theo **trung bình 5 seed** (`2026–2030`) của `Macro-F1` 3 lớp (kèm ràng buộc cứng `FPR tố oan <= alpha`), kiểm tra ý nghĩa thống kê bằng `bootstrap_ci` ghép cặp theo `group_id` (`B = 2000`, `seed = 317`).
- **Ước lượng giải tích baseline 2 tầng trên `val` (`y_3lop`, `N = 10,369`):**
  - Nguồn hợp thành: Tầng 1 `TF-IDF + LR` (`val N = 13,402`: `Nguoi = 10,378`, `AI = 3,024`; `TN=10,282, FP=96, FN=465, TP=2,559`, `ID_13_harness_baseline_t1.md`) kết hợp Tầng 2 (`val S1 N = 7,345`: `Thật = 1,958`, `Giả = 5,387`, `ID_14_baseline_t2.md`), loại `3,033` mẫu S2-Người không có nhãn Thật/Giả (`1,958 + 5,387 + 3,024 = 10,369`). Do các file dự đoán `.parquet` lưu trên Drive, bảng dưới đây là **ước lượng giải tích** từ ma trận nhầm lẫn Task 13 & Task 14 (giả định lỗi dương tính giả Tầng 1 `FP/Nguoi = 0,925%` phân bổ đều giữa `Thật` và `Giả`); kết hợp từng dòng theo `review_id` sẽ được kiểm chứng trực tiếp ở **Task 26 (`Pipeline 2 tầng v0`)**:

| Tổ hợp baseline 2 tầng (`t = 0,5`) | `Macro-F1` (3 lớp) | `F1_Thật` | `F1_Giả` | `F1_AI` | `Recall_Giả` | `FPR tố oan` (`Thật -> Giả/AI`) |
|---|---|---|---|---|---|---|
| `T1 (LR Text) + T2 (LR Text-only)` | `~0,6687` | `~0,2899` | `~0,8105` | `~0,9057` | `~0,9328` | `~0,8011` (`80,11%`) |
| `T1 (LR Text) + T2 (LR Text+Meta)` | `~0,6945` | `~0,3674` | `~0,8104` | `~0,9057` | `~0,9117` | `~0,7217` (`72,17%`) |
| `T1 (LR Text) + T2 (LR Text+Meta Balanced)` | `~0,7198` | `~0,4925` | `~0,7613` | `~0,9057` | `~0,7507` | `~0,4388` (`43,88%`) |

- **Lý do phương pháp chọn độ đo (Notebook GV `C7 §2.5–2.7, §6.1`):**
  - Tập `val` Tầng 2 (`S1`) có tỷ lệ dương tính `Giả = 73,34%` (`2,75:1`), làm `Accuracy` (`0,7334` ngay cả với `Dummy` toàn Giả) và sàn `PR-AUC` (`0,7334`) bị thổi phồng; đồng thời `class_weight="balanced"` tuy đẩy `Macro-F1` Tầng 2 từ `0,6090` lên `0,6493` nhưng làm méo xác suất (`ECE = 0,1398` so với `0,0305`). Do đó không dùng `Accuracy` hay `ROC-AUC` đơn lẻ mà chốt `Macro-F1` 3 lớp kết hợp trần `FPR tố oan <= alpha` khi chọn mô hình và quét ngưỡng `tau` (Task 35).

- **Bảng ngưỡng KPI-01..04 & trần `alpha`:**

| KPI | Độ đo | Ngưỡng đề xuất | So với baseline `val` | Người chốt | Trạng thái |
|---|---|---|---|---|---|
| `KPI-01` | Macro-F1 (3 lớp) | `>= 0,80` (tối thiểu; mục tiêu `>= 0,85` Plan §10.2) & `CI95(delta) > 0` | `+0,080` so với `T1+T2 Balanced (~0,7198)`; `+0,106` so với `T1+T2 Text+Meta (~0,6945)` | Lâm + Kiệt | Chờ Kiệt duyệt (Task 20) |
| `KPI-02` | Recall lớp Giả | `>= 0,80` (Plan §12.4) | `+0,049` so với `T1+T2 Balanced (~0,7507)`; giữ sàn khi siết `alpha` | Lâm + Kiệt | Chờ Kiệt duyệt (Task 20) |
| `KPI-03` | FPR tố oan (`alpha`) | `<= 0,15` (`alpha = 0,15`, Plan §12.4) | Giảm `-28,9` điểm % so với `Balanced (~43,88%)`; giảm `-57,2` điểm % so với `Text+Meta (~72,17%)` | Lâm + Kiệt | Chờ Kiệt duyệt (Task 20) |
| `KPI-04` | Tầng 1 (`AI vs Nguoi`) | `F1_AI >= 0,95` & `FPR (Nguoi -> AI) <= 0,01` | `F1_AI`: `+0,0488` so với `0,9012`; `FPR`: giữ trần `<= 1,00%` (baseline `0,93%`) | Lâm + Kiệt | Chờ Kiệt duyệt (Task 20) |

- **Diễn giải nghiệp vụ kiểm duyệt cho từng KPI & trần `alpha`:**
  - **`KPI-01` (`Macro-F1 >= 0,80`, mục tiêu `>= 0,85`):** Cả 3 baseline TF-IDF+LR trên `val` chỉ đạt `~0,6687–0,7198` do đánh giá theo `asin` chưa từng gặp (`unseen product`) khiến Tầng 2 nhận diện lớp `Thật` rất yếu (`F1_Thật = 0,29–0,49`). Ngưỡng `>= 0,80` đảm bảo hệ 2 tầng cân bằng cả 3 lớp (`Thật / Giả / AI`) vượt rõ rệt baseline tuyến tính (`>= +0,08` kèm `CI95` ghép cặp `> 0`), còn `>= 0,85` giữ làm mục tiêu SOTA + tối ưu ngưỡng `tau`.
  - **`KPI-02` (`Recall_Giả >= 0,80`):** Giữ khả năng phát hiện tối thiểu `80%` review giả mạo để bảo vệ người mua khỏi thao túng đánh giá. Không đặt `>= 0,90` vì ở baseline (`Text+Meta 0,9117`), Recall cao chỉ đạt được nhờ đánh dấu tràn lan khiến `FPR tố oan` vọt lên `72,17%`.
  - **`KPI-03` (`alpha = 0,15` — trần FPR tố oan `Thật -> Giả/AI <= 15%`):** Tố oan người mua thật (`43,9%–80,1%` ở baseline) sẽ làm kiểm duyệt viên quá tải xử lý khiếu nại và phá vỡ niềm tin người dùng. Chọn `alpha = 0,15` làm **ràng buộc cứng** khi tối ưu ngưỡng $(\tau_1, \tau_2)$ ở Task 35 (ưu tiên chuyển vùng xám sang hàng đợi kiểm duyệt theo `KPI.csv` Task 27 thay vì gắn cờ sai).
  - **`KPI-04` (`F1_AI >= 0,95` & `FPR_T1 <= 0,01`):** Gán nhầm review người thật thành nội dung AI tạo sinh (`Nguoi -> AI`) có chi phí uy tín cao, nên Tầng 1 bắt buộc giữ `FPR <= 1%` (baseline `0,93%` đã đạt chuẩn này với `Precision_AI = 0,9638`), đồng thời nâng `Recall_AI` (`0,8462` -> `>= 0,93+`) bằng Transformer (Task 24–25) để kéo `F1_AI` từ `0,9012` lên `>= 0,95`, hạn chế lỗi lan sang Tầng 2.

---

## 3. Hướng 1 — Shortlist ứng viên, Cổng kiểm định G1–G4 & Đối chứng *(Task 28 — ĐÃ CHỐT)*

- **Người đăng ký:** Kiệt (nhóm trưởng).
- **Cơ sở khảo sát:** `06_Results/h1_nang_cao/khao_sat_lam_giau.md` (Task 19 — đã gộp Task 8).
- **Đầu vào thực thi cho:** Task 31 (Lên chạy thử nhanh trên `val`), Task 36 (chốt E1/E2 + giả thuyết cơ chế), Task 37 (thực nghiệm 2×2), Task 44 (kiểm chứng cơ chế).

### 3.1 Shortlist 5 ứng viên đưa vào thử nhanh (Task 31)

| Mã | Tên ứng viên | Loại | Ngữ cảnh khai thác | Cách tính chi tiết (tương thích S1/S2 mới) | Rủi ro rò rỉ & Biện pháp chặn | Lý do chọn |
|---|---|---|---|---|---|---|
| **U1** | **`E_Nhóm` (Clustering & Outlier Features)** | **Ngang** | Nhóm & ngoại lai (Slide 8, Bước 5) | Fit K-means/GMM + LOF (`novelty=True`)/IsolationForest hoàn toàn trên vector đặc trưng của `train` (tách riêng: không gian văn bản cho Tầng 1; văn bản+meta cho Tầng 2). Trích: `cluster_id` (one-hot/distance), khoảng cách tới tâm cụm gần nhất, điểm ngoại lai. | Không dùng nhãn đích hay `asin` khi gom cụm; chuẩn hoá trước khi gom cụm; giữ nguyên nhãn cụm qua fold bằng Hungarian nếu cần. | Bắt buộc ở Bước 5 [BT3] và giúp kiểm chứng xem điểm ngoại lai/khoảng cách cụm có giúp tách các ca biên hay không. |
| **U2** | **`E_Hồi_quy` (Regression Residual Features)** | **Ngang** | Giá trị hồi quy (Slide 10, Bước 5) | Huấn luyện mô hình hồi quy (Ridge/LightGBM Regressor) trên `train` OOF để dự đoán đại lượng liên tục phi nhãn (vd. độ dài kỳ vọng hoặc `log1p(n_helpful)` từ cấu trúc văn bản ở S1), trích `y_hat` và phần dư `residual = y_actual - y_hat` làm đặc trưng cho **Tầng 2**. | Không hồi quy trên nhãn đích `y_t1`/`y_t2` hoặc ngày đăng `review_date`; chỉ fit trên 4 fold train cho từng fold OOF; **không dùng cho Tầng 1**. | Bắt buộc ở Bước 5 [BT3]; phần dư phản ánh mức độ "bất thường cấu trúc/tương tác" của review so với kỳ vọng. |
| **U3** | **`E_LM_Style` (GLTR Token Ranks + Perplexity + Stylometry)** | **Ngang** | Mô hình ngôn ngữ & Phong cách (Tầng 1) | Thuần văn bản (`text_clean`): (a) Thống kê phân bố hạng token (top-10, top-100, top-1000) & perplexity từ GPT-2 nhỏ (cache theo `review_id`); (b) Chỉ số phong cách & đọc hiểu (Flesch, type-token ratio, tỷ lệ từ dừng, độ dài câu TB). | Không dùng metadata nguồn, không dùng `rating`, `category`, hay dấu câu cuối nếu kiểm ablation. Bắt buộc qua G1 (`s_leak`) để tránh học độ dài làm lối tắt. | Phù hợp đặc thù S2-CG (GPT-2) ở Tầng 1 và cung cấp bằng chứng định lượng giải thích cho kiểm duyệt viên (Demo A4). |
| **U4** | **`E_Sem_Context` (Cross-Product Semantic Neighbor + Title-Body & Psycholinguistics)** | **Ngang** | Ngữ nghĩa & Ngữ cảnh S1 (Tầng 2) | (a) Độ tương đồng cosine lớn nhất (`max_sim_other_asin`) với các review khác trong `train` **loại trừ cùng `asin`** (chống rò nhãn qua sản phẩm); (b) Độ tương đồng SBERT giữa `review_title` và `review_text` (`0` nếu thiếu title, không tạo cờ thiếu); (c) Đặc trưng tâm lý-ngôn ngữ (đại từ ngôi 1, từ cảm thán/so sánh nhất, cảm xúc VADER). | Tuyệt đối không lấy tỷ lệ nhãn của láng giềng cùng `asin` (vì `asin` S1 thuần 1 nhãn); không dùng cờ thiếu `product_title` hay `review_date`; chỉ dùng cho **Tầng 2**. | Khai thác tín hiệu "review thuê lặp mẫu/khen chung chung" phát hiện trong EDA (`eda_08`) mà không rò rỉ `asin`. |
| **U5** | **`E_Aug_HumanAuth` (Targeted Text Augmentation: EDA / Back-Translation)** | **Dọc** | Tăng cường giữ nhãn cho lớp thiểu số S1 (`Human_Authentic`) | Chỉ áp dụng trên tập `train` của S1 (nơi `Human_Authentic` chiếm 26,7% vs `Human_Fake` 73,3%). Sinh tối đa `1` bản biến đổi cho mỗi dòng `Human_Authentic` bằng **EDA** (Wei & Zou 2019, `alpha=0.1`) hoặc **Back-Translation** (`en -> de -> en`, MarianMT). | **Cấm** đưa vào `val`/`test`; **cấm** dùng LLM để tránh biến câu người thành giống AI; bắt buộc qua cổng G2 (SBERT `>= 0,85` và `p_AI` không tăng quá `delta`). | Giải quyết trực tiếp mất cân bằng lớp 0,36 của S1 mà không làm méo xác suất như `class_weight="balanced"` (`ECE` tăng từ `0,03` lên `0,14` ở Task 14). |

### 3.2 Ngưỡng 4 cổng kiểm định G1–G4 (chốt trước — Plan §9.3)

Mỗi ứng viên làm giàu **chỉ được chấp nhận** vào dữ liệu chính thức khi vượt qua **đồng thời tất cả** các cổng áp dụng:

| Cổng | Áp dụng | Định nghĩa & Cách đo | Ngưỡng ĐẠT (Pass) | Hành động nếu TRƯỢT (Fail) |
|---|---|---|---|---|
| **G1 – Rò rỉ** | Ngang & Dọc | Huấn luyện Logistic Regression 5-fold (OOF) **chỉ trên các đặc trưng mới** để đoán `source` (`S1/S2`) và đoán `y_t1` (`AI/Người`), tính `s_leak = 1 - AUC_probe`. Với chiều Dọc: probe phân biệt "dòng sinh thêm vs dòng gốc". | - `AUC_probe < 0,90` (chặn cứng nếu `>= 0,90`).<br>- Nếu `0,70 <= AUC_probe < 0,90`: bắt buộc giải thích bằng cơ chế nội dung hợp lệ.<br>- Dòng sinh thêm: probe "sinh vs gốc" không mang thông tin nhãn (`AUC < 0,70`). | **Loại bỏ** đặc trưng/biến đổi gây rò nguồn hoặc rò nhãn. |
| **G2 – Trung thực nhãn** | **Dọc** | Đo trên mọi cặp `(x_gốc, x_tăng_cường)` thuộc `train`: (1) Độ tương đồng cosine SBERT (`all-MiniLM-L6-v2`); (2) Dự đoán của mô hình baseline Tầng 2 (`val_tier2` fit trên `train`); (3) Điểm `p_AI` từ mô hình Tầng 1. | - `SBERT_sim(x, x') >= 0,85`.<br>- Mô hình gốc giữ nguyên nhãn dự đoán (hoặc tỷ lệ lật nhãn `< 5%`).<br>- **`p_AI(x') - p_AI(x) <= 0,05`** (`delta = 0,05` chốt trước). | Lọc bỏ các dòng sinh không qua G2; nếu tỷ lệ bị lọc `> 30%`, loại bỏ phương pháp tăng cường đó. |
| **G3 – Hữu ích** | Ngang & Dọc | Chạy mô hình trên `val` với **5 seed** (`2026–2030`), đo `Delta Macro-F1 = Macro-F1(Raw + E) - Macro-F1(Raw)` và `CI95` bằng `bootstrap_ci` ghép cặp theo `group_id` (`B = 2000`, `seed = 317`). | - `mean(Delta Macro-F1) > 0`.<br>- **`CI95` không chứa 0** (cận dưới `CI95 > 0`). | Không đưa vào tổ hợp chính; ghi nhận kết quả âm trung thực. |
| **G4 – Ổn định** | Ngang & Dọc | Đo độ trôi phân phối `PSI(train -> val)` trên từng đặc trưng mới và chỉ số `S_san+` (tổng hợp CLDL theo Bước 4) trước và sau khi làm giàu. | - Mọi đặc trưng mới có `PSI(train -> val) < 0,10`.<br>- `S_san+(Raw + E) >= S_san+(Raw)`. | Loại đặc trưng có `PSI >= 0,10` hoặc làm giảm `S_san+`. |

### 3.3 Thiết kế các đối chứng bắt buộc (chống may mắn — Plan §9.1)

Để chứng minh lợi ích (nếu có) là **thật, không phải do may mắn hay thêm tham số**, mọi ứng viên vượt qua G1–G4 phải vượt qua thêm **3 điều kiện đối chứng**:

1. **Đối chứng xáo trộn (áp dụng cho E ngang):**
   - **Cách làm:** Giữ nguyên số cột, kiểu dữ liệu và phân phối biên của các cột làm giàu mới, nhưng **xáo trộn ngẫu nhiên giá trị các cột mới giữa các dòng** trong `train` và `val` (`seed = 317`).
   - **Điều kiện đạt:** Lợi ích `Delta Macro-F1(Raw + E_shuffled) - Macro-F1(Raw)` phải **biến mất** (về `≈ 0` hoặc `CI95` chứa `0`, và nhỏ hơn rõ rệt so với `Raw + E`).
2. **Đối chứng nhân bản (áp dụng cho E dọc):**
   - **Cách làm:** Thêm đúng `k` dòng vào tập `train` (bằng đúng số dòng đã thêm ở `E_dọc`) bằng cách **chép nguyên văn** các dòng gốc tương ứng trong `train` (oversampling nhân bản đơn thuần, `seed = 317`).
   - **Điều kiện đạt:** `Macro-F1(Raw + E_dọc) > Macro-F1(Raw + Nhân_bản)` trên `val` (trung bình 5 seed, `CI95` ghép cặp không chứa `0`).
3. **Nhất quán & vượt dao động seed:**
   - Lợi ích `Delta > 0` giữ **cùng chiều trên cả 5 fold OOF** và trên `val`.
   - Độ lớn lợi ích vượt dao động ngẫu nhiên giữa các seed: **`Delta > 2 * std(Macro-F1 của Raw trên 5 seed)`**.

---

## 4. Kết luận Task 36 — Hướng 1 chưa chốt E1/E2; đăng ký protocol Hướng 2

> Cập nhật theo kết quả Task 31, ngày 05/12/2026. Task 31 là thử nhanh seed 317, không phải kết quả G3 chính thức 5 seed. Không ứng viên nào được tuyên bố đạt đầy đủ G1–G4.

### 4.1 Kết luận Hướng 1 sau thử nhanh

| Ứng viên | Kết quả | Quyết định |
|---|---|---|
| U3 — E_LM_Style | G1 probe `y_t1` AUC `0,9325` → vượt ngưỡng chặn `0,90` | Không chọn làm E1/E2 chính thức |
| U4 — E_Sem_Context | G1 đạt; PSI G4 đạt (`0,0065`); chưa có G3 chính thức dương | Chưa chốt; không chạy 2×2 trước khi có G3 |
| U5 EDA | G2 trượt: loại `26,7%`, lật nhãn `5,3%` | Không chọn |
| U5 Back-Translation | G2 trượt: loại `35,6%`, lật nhãn `10,3%` | Không chọn |
| U1/U2 | Chưa có bằng chứng thử nhanh đủ để chốt G3 | Không chốt |

**Quyết định:** E1 và E2 của Hướng 1 **chưa được chốt**. Không đưa U3/U4/U5 vào thí nghiệm H0–H3 chính thức và không tuyên bố Hướng 1 đạt. Các kết quả Task 31 chỉ là bằng chứng thăm dò, được báo cáo trung thực.

### 4.2 Protocol Hướng 2 đăng ký trước (chỉ kích hoạt sau quyết định Task 50)

Hướng 2 cải tiến mô hình, không dùng khái niệm E1/E2. Khi được Kiệt và Lâm kích hoạt ở Task 50, chạy ba cấu hình trên cùng `split_t11`, không mở test:

| Mã | Cấu hình | Mục đích |
|---|---|---|
| M0 | Baseline Task 14/Task 32 phù hợp cùng input | Đối chứng mô hình |
| M1 | Gated Text–Metadata Fusion + Cross-Entropy | Tách tác động của gating |
| M2 | Gated Text–Metadata Fusion + Asymmetric Focal Loss (`alpha_That=0,65`, `alpha_Gia=0,35`, `gamma=1,5`) | Cấu hình Hướng 2 đề xuất |

**Input được phép:** `text_clean` và metadata hợp lệ của S1: `review_title`, `n_helpful`, `n_photos` cùng các biến dẫn xuất đã fit trên train. Cấm `vp`, `rating`, `category_raw`, `product_id/asin`, `review_date` và mọi nhãn đích làm feature.

**Protocol:** seed mặc định `317` cho phát triển; OOF trên train theo `fold`; chọn epoch/siêu tham số/ngưỡng chỉ trên OOF/val; báo cáo text-only và text+metadata; chạy đủ 5 seed `2026–2030` nếu Hướng 2 được kích hoạt; bootstrap CI95 theo `group_id`, `B=2000`, seed `317`.

**Độ đo và điều kiện đạt:** Macro-F1 là độ đo chính; kèm F1 Thật/Giả, Balanced Accuracy, PR-AUC, ECE và FPR tố oan. Không tuyên bố cải thiện nếu CI95 của delta Macro-F1 chứa 0 hoặc FPR vượt `alpha=0,15`. Không cập nhật `so_lieu_chot.json` và không mở test ở Task 36.

**Giả thuyết Hướng 2:** Gated Fusion sẽ giảm việc metadata yếu/thiếu chi phối dự đoán bằng cách học trọng số giữa text và metadata; Asymmetric Focal Loss với trọng số cao hơn cho lớp Thật sẽ giảm `Thật → Giả`, tăng F1 Thật và giảm FPR tố oan so với M0. Đây là giả thuyết cần kiểm chứng, không phải kết quả đã xác nhận.

**Trạng thái:** Task 34 pilot là bằng chứng khả thi (`Macro-F1=0,67909` trên val S1, 2 epoch), chưa phải kết quả Hướng 2 chính thức. Full ablation M0/M1/M2 chỉ chạy sau khi Task 50 kích hoạt Hướng 2.

### 4.3 Trách nhiệm tiếp theo

- Task 37: vẫn đánh giá D0–D3 Bước 5 cơ bản, độc lập với Hướng 1/Hướng 2.
- Task 50: Kiệt và Lâm quyết định Hướng 1/Hướng 2 sau các kết quả stability/phân tích liên quan.
- Task 34: cung cấp khung pilot; không tự động kích hoạt full Hướng 2.
- Task 51: test chỉ mở một lần theo quy định, sau khi PRE_REGISTRATION được đóng băng.

### 4.4 Phê duyệt cập nhật

- **Người ghi:** Kiệt (nhóm trưởng)
- **Ngày:** 05/12/2026
- **Trạng thái:** Đăng ký trước Task 36; chờ đồng quyết định cuối Hướng 1/Hướng 2 tại Task 50.

---

---

## 5. Đóng băng cuối T5 *(Chờ cuối T5 trước khi mở `test`)*

- **Hệ thống chọn cho Tầng 1:** *(Chờ T5)*
- **Hệ thống chọn cho Tầng 2 (chỉ văn bản & văn bản+metadata):** *(Chờ T5)*
- **Ngưỡng ghép `tau1`, `tau2` tối ưu trên OOF:** *(Chờ T5)*
- **Quyết định nhánh nâng cao:** `[ ] Hướng 1 Đạt` / `[ ] Chuyển Hướng 2` *(Chờ T5)*
- **SHA-256 của `PRE_REGISTRATION.md` khi đóng băng:** *(Điền cuối T5)*
